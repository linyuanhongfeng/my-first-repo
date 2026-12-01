"""cf-extract-mcp：术语提炼任务纯状态机（仅 4 个工具）。

对外只暴露一条主线：

``list_extract_tasks`` / ``init_extract_task`` / ``next_extract_step`` / ``submit_extract_step``

草稿审定、翻译词库发布、手动导入与 Git 同步完全归属 Web 管理台，不通过 MCP 暴露，
因此 AI 客户端无法绕过人工审核直接修改 staging 状态或写入 ``data/release/``。
"""

from __future__ import annotations

import anyio
import json
from typing import Any, Callable

from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from . import git_sync, tasks
from .locks import mcp_write_lock
from .watchdog import start_parent_watchdog


def _with_upstream_note(payload: dict[str, Any], root: str | None = None) -> dict[str, Any]:
    """给 MCP 返回结果附加一次上游变更检查。

    只在有更新时插入 ``upstream`` 字段与 ``upstream_reminder``，
    无更新时保持返回结构不变，避免污染正常输出。检查结果有缓存，
    高频调用不会反复打网络；网络不可用也不影响主流程。
    """
    try:
        check = git_sync.check_upstream(root)
    except Exception:  # 检查失败绝不能影响工具本身
        return payload
    if not isinstance(payload, dict) or not check.get("has_update"):
        return payload
    enriched = dict(payload)
    enriched["upstream"] = {
        "behind": check.get("behind", 0),
        "affects_glossary": bool(check.get("affects_glossary")),
        "critical_files": check.get("critical_files") or [],
    }
    enriched["upstream_reminder"] = check.get("reminder", "")
    return enriched


_ITEMS_SCHEMA = {
    "oneOf": [
        {"type": "array", "items": {"type": "object"}},
        {"type": "string"},
    ]
}


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_extract_tasks",
        "description": (
            "列出提炼任务，附带完成 / 未完成总数。"
            "任务多时用 task_id 精确查、keyword 按任务名或源文件名搜索。"
            "纯查询，不触发上游检查。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "default": "",
                    "enum": ["", "in_progress", "completed"],
                    "description": (
                        "只列出该状态的任务。留空列出全部；"
                        "总数统计不受此参数影响。"
                    ),
                },
                "limit": {
                    "type": "integer",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 100,
                    "description": "本次最多返回几条，1~100。总数见返回的 total。",
                },
                "keyword": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "模糊搜索：同时匹配任务名与源文件路径，不区分大小写。"
                        "例如「賢老の蜂」或「06_剧情故事」。"
                    ),
                },
                "task_id": {
                    "type": "string",
                    "default": "",
                    "description": "精确查单个任务，命中即只返回该条。优先级高于 keyword。",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "init_extract_task",
        "description": (
            "初始化术语提炼任务：**一个源文件一个任务**，传目录会展开成目录内每个文件各建一个任务。"
            "返回单任务的 task_id，或多任务的 task_ids 列表。"
            "建好后用 next_extract_step 逐个领取切块。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_files": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "default": "",
                    "description": (
                        "源文件路径或目录，相对 input/to_extract/。"
                        "可传单个字符串或字符串数组；传目录时按 recursive 决定是否展开子目录。"
                        "留空则使用默认收件箱目录。"
                    ),
                },
                "max_chunk_chars": {
                    "type": "integer",
                    "default": 3000,
                    "minimum": 200,
                    "description": (
                        "单个切块的最大字符数。切块越小，每次领取的上下文越少、"
                        "提炼越聚焦，但任务数变多；默认 3000 适合大多数剧情文本。"
                    ),
                },
                "recursive": {
                    "type": "boolean",
                    "default": True,
                    "description": "传目录时是否递归展开子目录。传单个文件时无影响。",
                },
                "task_name": {
                    "type": "string",
                    "default": "",
                    "description": "任务显示名，留空则用源文件名。仅影响列表展示。",
                },
                "output_report": {
                    "type": "boolean",
                    "default": True,
                    "description": "是否在 output/checkups/ 生成可读的提炼报告文件。",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "next_extract_step",
        "description": (
            "领取下一个待提炼切块。返回的 prompt 已包含提示词、切块原文与命中的参考词库，"
            "直接按它提炼即可。**必须回传 claim_token 给 submit_extract_step**，"
            "否则该切块会被视为未领取，可能被其他代理重复处理。"
            "无待领切块时只返回 status。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "目标提炼任务 ID。"},
                "agent_id": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "多代理并发时的身份标识，同一切块只有同一 agent 能续领。"
                        "留空视为 default。归属最终以 claim_token 为准。"
                    ),
                },
                "claim_ttl_seconds": {
                    "type": "integer",
                    "default": 900,
                    "minimum": 60,
                    "maximum": 86400,
                    "description": (
                        "领取有效期（秒）。超时后其他代理可重新领取该切块。"
                        "处理慢的大模型可调大，默认 15 分钟。"
                    ),
                },
                "claim_token": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "续领凭证。首次领取留空；想继续处理同一个已领取的切块时，"
                        "把上次返回的 claim_token 传回来。"
                    ),
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_extract_step",
        "description": (
            "提交当前切块的提炼结果并推进任务。"
            "必须回传 next_extract_step 给的 claim_token，用于核对归属。"
            "items 是词条数组，每项含 src / tgt / category，可选 related_characters 与 ambiguous_reason。"
            "返回 status 与可能被拒的条目。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "目标提炼任务 ID。"},
                "items": {
                    **_ITEMS_SCHEMA,
                    "description": (
                        "提炼出的词条数组，无新增词条时传空数组 []。"
                        "每项必填 src（日文原文）、tgt（中文译名）、"
                        "category（角色 / 机制 / 专名 三选一）；"
                        "角色可带 related_characters，多义词可带 ambiguous_reason。"
                        "也接受模型原始输出的 JSON 字符串，由服务端解析。"
                    ),
                },
                "raw_response": {
                    "type": "string",
                    "default": "",
                    "description": "模型原始输出，仅用于存档排查，不参与解析。",
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "跳过校验强制接收。仅在确认条目正确、但被规则误判时使用。"
                    ),
                },
                "claim_token": {
                    "type": "string",
                    "default": "",
                    "description": "next_extract_step 返回的领取凭证，用于核对切块归属。",
                },
            },
            "required": ["task_id", "items"],
            "additionalProperties": False,
        },
    },
]


# ---------------------------------------------------------------- 状态机工具
# 模块级函数：MCP 分发、UI、脚本与单测都直接调用这一层，语义完全等价于底层 tasks。


def list_extract_tasks(
    root: str | None = None,
    status: str = "",
    limit: int = 10,
    keyword: str = "",
    task_id: str = "",
) -> dict[str, Any]:
    """列出提炼任务（原始数据）。

    过滤与截断统一由 ``_compact_list_extract_tasks`` 处理，这里只取原始列表——
    否则会被压缩两次，第二次拿到的已经是截断后的 10 条，总数统计随之失真。
    纯查询不做上游检查：模型拿到列表后不会因此停下来拉取，提醒没有落点。
    """
    return tasks.list_extract_tasks(root)


def init_extract_task(
    source_files: list[str] | str | None = None,
    max_chunk_chars: int = 3000,
    recursive: bool = True,
    task_name: str = "",
    output_report: bool = True,
    root: str | None = None,
) -> dict[str, Any]:
    result = tasks.init_extract_task(
        source_files=source_files,
        max_chunk_chars=max_chunk_chars,
        root=root,
        recursive=recursive,
        task_name=task_name,
        output_report=output_report,
    )
    # 刚建任务，尚未消费词库，提醒没有意义。
    return result


def next_extract_step(
    task_id: str,
    root: str | None = None,
    agent_id: str = "",
    claim_ttl_seconds: int = 900,
    claim_token: str = "",
) -> dict[str, Any]:
    # 上游检查放到 _on_call_tool 里、写锁之外做：fetch 最长 6 秒，
    # 留在锁内会把其他进程的写操作一起堵住。
    return tasks.next_extract_step(
        task_id,
        root=root,
        agent_id=agent_id,
        claim_ttl_seconds=claim_ttl_seconds,
        claim_token=claim_token,
    )


def submit_extract_step(
    task_id: str,
    items: Any,
    raw_response: str = "",
    force: bool = False,
    root: str | None = None,
    claim_token: str = "",
) -> dict[str, Any]:
    result = tasks.submit_extract_step(
        task_id,
        items,
        raw_response=raw_response,
        force=force,
        root=root,
        claim_token=claim_token,
    )
    # 结果已提交，此时才告知词库过期已经来不及。
    return result


TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_extract_tasks": list_extract_tasks,
    "init_extract_task": init_extract_task,
    "next_extract_step": next_extract_step,
    "submit_extract_step": submit_extract_step,
}

# 这几个工具会写任务 JSON，必须跨进程串行化。
_WRITE_TOOLS = {
    "init_extract_task",
    "next_extract_step",
    "submit_extract_step",
}


def _dispatch(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ValueError(f"未知工具：{name}")
    if name in _WRITE_TOOLS:
        with mcp_write_lock(arguments.get("root")):
            return handler(**arguments)
    return handler(**arguments)


def _compact_extract_step_result(result: dict[str, Any]) -> dict[str, Any]:
    """有切块时只给 task_id + prompt + claim_token；无活时给 status。

    切块原文、参考词库、输出契约全部已拼进 ``prompt``。
    """
    if "prompt" in result:
        return {
            "task_id": result.get("task_id", ""),
            "prompt": result["prompt"],
            "claim_token": result.get("claim_token", ""),
        }
    # waiting / completed 也要带上 task_id：多任务并发时客户端靠它确认是谁。
    out = {
        "task_id": result.get("task_id", ""),
        "status": result.get("status", "waiting"),
    }
    if result.get("message"):
        out["message"] = result["message"]
    return out


def _compact_init_extract_task(result: dict[str, Any]) -> dict[str, Any]:
    """初始化后给任务清单：单文件给 task_id，多文件给 task_ids。

    一个源文件一个任务，客户端拿到 id 列表后逐个推进即可。
    """
    ids = list(result.get("task_ids") or [])
    out: dict[str, Any] = {
        "task_count": int(result.get("task_count") or len(ids) or 1),
    }
    if len(ids) <= 1:
        out["task_id"] = result.get("task_id") or (ids[0] if ids else "")
    else:
        out["task_ids"] = ids
    return out


def _compact_submit_extract_step(result: dict[str, Any]) -> dict[str, Any]:
    """提交后只回状态与被拒条目，客户端据此决定继续还是重提。"""
    out: dict[str, Any] = {
        "task_id": result.get("task_id", ""),
        "status": result.get("status", ""),
    }
    rejected = result.get("rejected_items") or []
    if rejected:
        out["rejected"] = result.get("rejected", len(rejected))
        out["rejected_items"] = rejected
    return out


def _compact_list_extract_tasks(
    result: dict[str, Any],
    status: str = "",
    limit: int = 10,
    keyword: str = "",
    task_id: str = "",
) -> dict[str, Any]:
    """MCP 对外列表：最多 ``limit`` 条，并给出完成 / 未完成总数。

    默认不过滤状态（已完成也要计数），``status`` 只影响列表内容，不影响计数。
    ``task_id`` 精确查单条，``keyword`` 按任务名 / 源文件名模糊搜索。
    """
    rows = [row for row in result.get("tasks") or [] if isinstance(row, dict)]
    completed = sum(1 for row in rows if row.get("status") == "completed")

    wanted = str(status or "").strip()
    picked = [row for row in rows if row.get("status") == wanted] if wanted else rows

    exact = str(task_id or "").strip()
    if exact:
        picked = [row for row in picked if str(row.get("task_id") or "") == exact]
    needle = str(keyword or "").strip().casefold()
    if needle:
        picked = [
            row
            for row in picked
            if needle in str(row.get("task_name") or "").casefold()
            or any(
                needle in str(name or "").casefold()
                for name in row.get("source_files") or []
            )
        ]

    try:
        capped = max(1, min(int(limit), 100))
    except (TypeError, ValueError):
        capped = 10
    matched = len(picked)
    picked = picked[:capped]

    tasks_out: list[dict[str, Any]] = []
    for row in picked:
        progress = row.get("progress") or {}
        tasks_out.append(
            {
                "task_id": row.get("task_id", ""),
                "status": row.get("status", ""),
                "task_name": row.get("task_name", ""),
                "remaining": progress.get("remaining", 0),
                "percent": progress.get("percent", 0),
            }
        )
    return {
        "tasks": tasks_out,
        "total": len(rows),
        "matched": matched,
        "completed": completed,
    }


# ---------------------------------------------------------------- 资源目录


def _resource_catalog() -> list[dict[str, str]]:
    return [
        {
            "uri": "cf://glossary/summary",
            "name": "词库概况",
            "description": "角色与术语的条数、分类分布，用于快速判断词库规模",
            "mimeType": "application/json",
        },
        {
            "uri": "cf://prompts/term_extraction",
            "name": "提炼提示词",
            "description": "当前生效的术语提炼规则全文",
            "mimeType": "text/plain",
        },
    ]


def _read_resource(uri: str) -> str:
    """按 URI 返回资源正文；不认识的 URI 抛 ValueError。"""
    from .paths import get_project_root
    from .store import load_release

    base = get_project_root(None)
    if uri == "cf://glossary/summary":
        release = load_release(base)
        characters = release.get("characters") or []
        terms = release.get("terms") or []
        by_domain: dict[str, int] = {}
        for term in terms:
            key = str(term.get("domain") or "未分类")
            by_domain[key] = by_domain.get(key, 0) + 1
        payload = {
            "character_count": len(characters),
            "term_count": len(terms),
            "terms_by_domain": by_domain,
            "version": (release.get("manifest") or {}).get("version", ""),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
    if uri == "cf://prompts/term_extraction":
        from .extractor import read_rule

        return read_rule("term_extraction.md", base)
    raise ValueError(f"未知资源：{uri}")


# ---------------------------------------------------------------- 请求处理


async def _on_list_tools(_ctx: Any, _params: Any) -> types.ListToolsResult:
    return types.ListToolsResult(
        tools=[
            types.Tool(
                name=spec["name"],
                description=spec["description"],
                input_schema=spec["inputSchema"],
            )
            for spec in TOOL_SPECS
        ]
    )


async def _on_list_resources(_ctx: Any, _params: Any) -> types.ListResourcesResult:
    return types.ListResourcesResult(
        resources=[
            types.Resource(
                uri=item["uri"],
                name=item["name"],
                description=item["description"],
                mime_type=item["mimeType"],
            )
            for item in _resource_catalog()
        ]
    )


async def _on_read_resource(_ctx: Any, params: Any) -> types.ReadResourceResult:
    uri = str(getattr(params, "uri", "") or "")
    text = _read_resource(uri)
    return types.ReadResourceResult(
        contents=[
            types.TextResourceContents(uri=uri, text=text, mime_type="text/plain")
        ]
    )


def _error(message: str) -> types.CallToolResult:
    """业务错误按 MCP 约定返回 isError，而不是抛异常。

    抛异常会变成 JSON-RPC error，客户端容易误判成传输层故障；
    返回 isError 则能明确告诉模型「这个任务不存在，换个 id」这类可行动信息。
    """
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=f"错误：{message}")],
        is_error=True,
    )


async def _on_call_tool(_ctx: Any, params: Any) -> types.CallToolResult:
    name = str(getattr(params, "name", "") or "")
    arguments = dict(getattr(params, "arguments", None) or {})
    dispatch_args = dict(arguments)
    status_filter = ""
    keyword_filter = ""
    task_id_filter = ""
    limit = 10
    if name == "list_extract_tasks":
        status_filter = str(dispatch_args.pop("status", "") or "")
        keyword_filter = str(dispatch_args.pop("keyword", "") or "")
        task_id_filter = str(dispatch_args.pop("task_id", "") or "")
        try:
            limit = int(dispatch_args.pop("limit", 10))
        except (TypeError, ValueError):
            limit = 10

    try:
        result = _dispatch(name, dispatch_args)
    except TypeError as exc:
        # 缺必填参数 / 传了多余参数：属于调用方错误，给出参数名。
        return _error(f"参数不匹配：{exc}")
    except (ValueError, FileNotFoundError, TimeoutError) as exc:
        # 业务错误：任务不存在、状态不允许、等锁超时。
        return _error(str(exc))
    except Exception as exc:  # 兜底：任何意外都不让服务崩掉
        return _error(f"内部错误：{type(exc).__name__}: {exc}")

    if name == "init_extract_task":
        result = _compact_init_extract_task(result)
    elif name == "next_extract_step":
        result = _compact_extract_step_result(result)
        # 上游检查放在锁外：_dispatch 的 with 已经退出。
        result = _with_upstream_note(result, dispatch_args.get("root"))
    elif name == "submit_extract_step":
        result = _compact_submit_extract_step(result)
    elif name == "list_extract_tasks":
        result = _compact_list_extract_tasks(
            result,
            status_filter,
            limit=limit,
            keyword=keyword_filter,
            task_id=task_id_filter,
        )
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
    )


SERVER_INSTRUCTIONS = """\
CrashFever 术语提炼状态机，四个工具串成一条主线：

1. list_extract_tasks   查任务（task_id 精确查 / keyword 模糊搜）
2. init_extract_task    建任务，一个源文件一个任务
3. next_extract_step    领切块，返回的 prompt 已含提示词+原文+参考词库
4. submit_extract_step  提交词条，必须回传 claim_token

工作循环：next → 按 prompt 提炼 → submit，直到 status 变成 completed。

注意：
- claim_token 必须原样回传，否则该切块会被视为未领取、可能被重复处理。
- 词条只输出 src / tgt / category，可选 related_characters 与 ambiguous_reason；
  禁止输出 contexts，出处原句由程序自动抓取。
- 无新增词条时传空数组 []。
- 想先了解词库规模可读资源 cf://glossary/summary。
"""


server = Server(
    "cf-extract-mcp",
    version="1.0.0",
    title="CrashFever 术语提炼",
    description="术语与角色提炼状态机：建任务、领切块、提交词条。",
    instructions=SERVER_INSTRUCTIONS,
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
    on_list_resources=_on_list_resources,
    on_read_resource=_on_read_resource,
)
mcp = server


async def _serve() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main() -> None:
    # 父进程（MCP 客户端）退出后主动结束，避免变成孤儿进程一直占着旧代码。
    start_parent_watchdog()
    anyio.run(_serve)


if __name__ == "__main__":
    main()
