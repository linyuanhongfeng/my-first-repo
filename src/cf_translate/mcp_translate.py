"""cf-translate-mcp：正文翻译任务纯状态机（仅 4 个工具）。

对外只暴露一条主线：

``list_translate_tasks`` / ``init_translate_task`` / ``next_translate_step`` / ``submit_translate_step``

``submit_translate_step`` 是两阶段统一提交入口：按任务当前 ``status`` 自动路由到
``profiling``（整体分析）或 ``translating``（分组译文）。
草稿审定、翻译词库发布、手动导入与 Git 同步完全归属 Web 管理台，不通过 MCP 暴露。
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
    无更新时保持返回结构不变。检查结果有缓存，且失败不影响主流程。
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


def _any_payload() -> dict[str, Any]:
    return {
        "oneOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "object"}},
            {"type": "object"},
        ]
    }


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_translate_tasks",
        "description": (
            "列出翻译任务，附带完成 / 未完成总数。"
            "任务多时用 task_id 精确查、keyword 按任务名或源文件名搜索。"
            "纯查询，不触发上游检查。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "default": 10,
                    "minimum": 1,
                    "maximum": 100,
                    "description": "本次最多返回几条，1~100。总数见返回的 total。",
                },
                "status": {
                    "type": "string",
                    "default": "",
                    "enum": ["", "profiling", "translating", "completed"],
                    "description": (
                        "只列出该阶段的任务。留空列出全部；总数统计不受影响。"
                    ),
                },
                "keyword": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "模糊搜索：同时匹配任务名与源文件路径，不区分大小写。"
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
        "name": "init_translate_task",
        "description": (
            "初始化正文翻译任务：**一个源文件一个任务**，各自独立分析、独立翻译互不干扰。"
            "返回单任务的 task_id，或多任务的 task_ids 列表。"
            "建好后用 next_translate_step 先做整体分析（profile），再做逐组翻译。"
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
                        "源文件路径或目录，相对 input/to_translate/。"
                        "可传单个字符串或字符串数组。留空则使用默认收件箱目录。"
                    ),
                },
                "target_units": {
                    "type": "integer",
                    "default": 40,
                    "minimum": 1,
                    "description": (
                        "每组的理想待译单元数。越小每次任务越轻、上下文越聚焦；"
                        "默认 40 适合剧情对话。"
                    ),
                },
                "target_chars": {
                    "type": "integer",
                    "default": 2500,
                    "minimum": 100,
                    "description": "每组的目标字符数，与 target_units 共同决定分组大小。",
                },
                "max_chars": {
                    "type": "integer",
                    "default": 3500,
                    "minimum": 100,
                    "description": (
                        "单组字符数硬上限。超过会强制切组，防止单次请求过大。"
                    ),
                },
                "task_name": {
                    "type": "string",
                    "default": "",
                    "description": "任务显示名，留空则用源文件名。仅影响列表展示。",
                },
                "output_report": {
                    "type": "boolean",
                    "default": True,
                    "description": "是否在 output/checkups/ 生成可读的翻译报告文件。",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "next_translate_step",
        "description": (
            "取当前阶段的待办：先返回该文件的整体分析任务（profiling），"
            "全部分析完成后才返回各组待译单元（translating）。"
            "多代理并发时传不同的 agent_id 避免抢同一组。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "目标翻译任务 ID。"},
                "agent_id": {
                    "type": "string",
                    "default": "",
                    "description": (
                        "多代理并发时的身份标识，同一组只有同一 agent 能续领。"
                        "留空视为 default。"
                    ),
                },
                "claim_ttl_seconds": {
                    "type": "integer",
                    "default": 900,
                    "minimum": 60,
                    "maximum": 86400,
                    "description": (
                        "领取有效期（秒）。超时后其他代理可重新领取。默认 15 分钟。"
                    ),
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_translate_step",
        "description": (
            "两阶段统一提交入口，按任务当前状态自动路由。"
            "profiling 阶段必须传 profile（story_theme / narrative_focus / characters / relations）；"
            "translating 阶段必须传 units（每项含 unit_id 与 translation）。"
            "阶段与参数不匹配时直接报错，不做兜底推断。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "目标翻译任务 ID。"},
                "profile": {
                    **_any_payload(),
                    "description": (
                        "仅 profiling 阶段使用：整体分析结果，含 story_theme、"
                        "narrative_focus、characters、relations。"
                    ),
                },
                "units": {
                    **_any_payload(),
                    "description": (
                        "仅 translating 阶段使用：译文数组，每项含 unit_id 与 translation。"
                        "也接受模型原始输出的 JSON 字符串。"
                    ),
                },
                "force": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "跳过 QA 硬伤校验强制接收。仅在确认译文正确、但被规则误判时使用。"
                    ),
                },
                "raw_response": {
                    "type": "string",
                    "default": "",
                    "description": "模型原始输出，仅用于存档排查，不参与解析。",
                },
            },
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
]


# ---------------------------------------------------------------- 出口裁剪
#
# 提示词已经把术语、文风、档案、输出契约、待译原文都拼进 ``prompt`` 了，
# 返回值里再给一份属于重复传输：LLM 客户端只读 prompt，这些字段它不会看。
# 绝对路径同样不适合外发——换台机器就不存在了。

_INIT_DROP = {
    "snapshot",
    "report_files",
    "kind",
    "translation_doc",
    # progress 的 12 个键里有 5 个是顶层副本，其余是管理台用的统计，
    # MCP 客户端只看 status 与 task_id。
    "progress",
    "match_summary",
    "group_count",
    "unit_count",
    "document_profile_enabled",
}
# profile_required / next_action / profile_chunks 必须保留：调用方要靠它们
# 判断「能不能直接翻」。剔掉的话客户端只能凭 status 猜，容易跳过提炼。

# next_*_step 只回 task_id + phase + prompt（+ group 标识）：原文、术语、
# 档案、输出契约、unit_id 全在 prompt 里。group 只留标识，供多代理核对分工。
_STEP_KEEP = {"task_id", "phase", "prompt"}
# 没有可领取的活时不会有 prompt，此时状态本身才是唯一信息。
_STEP_STATUS_KEEP = {"task_id", "status", "phase", "retry_after", "message"}


def _slim_init(payload: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in payload.items() if k not in _INIT_DROP}
    rows = out.get("tasks")
    if isinstance(rows, list):
        trimmed = [
            {k: v for k, v in row.items() if k not in _INIT_DROP and k != "ok"}
            if isinstance(row, dict)
            else row
            for row in rows
        ]
        # 单文件时 tasks[0] 与顶层字段逐项重复，只保留 task_ids。
        if len(trimmed) <= 1:
            out.pop("tasks", None)
        else:
            out["tasks"] = trimmed
    return out


def _slim_step(payload: dict[str, Any]) -> dict[str, Any]:
    """有活可领时只给 task_id + phase + prompt（+ group 标识）；无活时给状态。

    原文、术语、档案、输出契约、``unit_id`` 全部已拼进 ``prompt``：
    原文段是 ``[1] ジェリー`` 形式，输出契约要求模型原样回填该编号，
    所以 ``units`` 不必再单独返回。``group`` 只留 ``group_id``，
    多代理并发时靠它核对各自领到的组。
    """
    if not payload.get("prompt"):
        return {k: v for k, v in payload.items() if k in _STEP_STATUS_KEEP}
    out = {k: v for k, v in payload.items() if k in _STEP_KEEP}
    group = payload.get("group")
    if isinstance(group, dict) and group.get("group_id"):
        out["group"] = {"group_id": group["group_id"]}
    return out


_SUBMIT_DROP = {
    # 管理台用的统计字段；客户端只看 status / next。
    "progress",
    "revision",
    "translation_doc",
    "group_id",
    "profile_index",
    "characters",
    "relations",
}


def _slim_submit(payload: dict[str, Any]) -> dict[str, Any]:
    """提交结果只回状态与问题明细。

    ``qa`` 逐句返回时 40 句要 5600+ 字符，而客户端只需知道哪几句有问题。
    两类问题分开报，不能只给数量：

    - ``qa_failed``：硬伤（severity=error），提交被退回，必须修；
    - ``qa_warned``：软告警（severity=warn），已写入但需要人看一眼。

    只回 ``qa_warning_count`` 而不给内容时，客户端知道「有 1 条告警」
    却不知道是哪句、什么原因，等于没报。
    """
    out = {k: v for k, v in payload.items() if k not in _SUBMIT_DROP}

    qa = out.pop("qa", None)
    if isinstance(qa, list):
        rows = [item for item in qa if isinstance(item, dict)]
        failed: list[dict[str, Any]] = []
        warned: list[dict[str, Any]] = []
        for item in rows:
            issues = item.get("warnings") or []
            soft = [w for w in issues if w.get("severity") != "error"]
            if item.get("passed") is False:
                failed.append(item)
            elif soft:
                # 只留必要字段：句号、原文、译文、告警明细。
                warned.append(
                    {
                        "unit_id": item.get("unit_id"),
                        "source": item.get("source", ""),
                        "translation": item.get("translation", ""),
                        "warnings": soft,
                    }
                )
        out["qa_passed"] = len(rows) - len(failed)
        if failed:
            out["qa_failed"] = failed
        if warned:
            out["qa_warned"] = warned

    summary = out.get("translation_summary")
    if isinstance(summary, dict):
        out["translation_summary"] = {
            key: summary.get(key)
            for key in ("qa_passed_count", "qa_warning_count", "qa_pass_rate")
            if key in summary
        }
    return out


# ---------------------------------------------------------------- 状态机工具


_LIST_LIMIT_DEFAULT = 10
_LIST_LIMIT_MAX = 100

# MCP 列表只给「这个任务是哪个、做到哪了」。时间戳、命中统计、group/unit
# 计数都是管理台看的，模型读完不会用；progress 压到 percent + phase 两项。
_LIST_KEEP = (
    "task_id",
    "status",
    "document_name",
    "source_files",
    "group_count",
    "unit_count",
)


def _slim_list_row(row: dict[str, Any]) -> dict[str, Any]:
    """把翻译任务裁到 MCP 客户端真正会用到的字段。"""
    out = {key: row[key] for key in _LIST_KEEP if key in row}
    progress = row.get("progress") or {}
    out["progress"] = {
        "percent": progress.get("percent", 0),
        "phase": progress.get("phase", row.get("status", "")),
    }
    return out


def list_translate_tasks(
    root: str | None = None,
    limit: int = _LIST_LIMIT_DEFAULT,
    status: str = "",
    keyword: str = "",
    task_id: str = "",
) -> dict[str, Any]:
    """列出翻译任务：最多返回 ``limit`` 条，并给出完成 / 未完成总数。

    每次都从 ``data/tasks/`` 重新读取，计数与列表自动反映最新状态。
    ``task_id`` 精确查单条，``keyword`` 按任务名 / 源文件名模糊搜索，
    ``status`` 按阶段过滤；三者都只影响列表内容，不影响总数统计。
    """
    data = tasks.list_translate_tasks(root)
    rows = [row for row in data.get("tasks") or [] if isinstance(row, dict)]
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
        capped = max(1, min(int(limit), _LIST_LIMIT_MAX))
    except (TypeError, ValueError):
        capped = _LIST_LIMIT_DEFAULT
    matched = len(picked)
    shown = [_slim_list_row(row) for row in picked[:capped]]
    # 纯查询不做上游检查：模型拿到列表后不会因此停下来拉取。
    return {
        "tasks": shown,
        "total": len(rows),
        "matched": matched,
        "completed": completed,
    }


def init_translate_task(
    source_files: list[str] | str | None = None,
    target_units: int = 40,
    target_chars: int = 2500,
    max_chars: int = 3500,
    task_name: str = "",
    output_report: bool = True,
    root: str | None = None,
) -> dict[str, Any]:
    # 刚建任务，尚未消费词库，提醒没有意义。
    return _slim_init(
        tasks.init_translate_task(
            source_files=source_files,
            root=root,
            target_units=target_units,
            target_chars=target_chars,
            max_chars=max_chars,
            task_name=task_name,
            output_report=output_report,
        )
    )


def next_translate_step(
    task_id: str,
    root: str | None = None,
    agent_id: str = "",
    claim_ttl_seconds: int = 900,
) -> dict[str, Any]:
    return _with_upstream_note(
        _slim_step(
            tasks.next_translate_step(
                task_id,
                root,
                agent_id=agent_id,
                claim_ttl_seconds=claim_ttl_seconds,
            )
        ),
        root,
    )


def submit_translate_step(
    task_id: str,
    units: Any = None,
    *,
    profile: Any = None,
    force: bool = False,
    raw_response: str = "",
    root: str | None = None,
) -> dict[str, Any]:
    """两阶段统一提交：按任务当前 status 严格路由到 profile / translate。

    阶段与参数必须对应：``profiling`` 只认 ``profile``，``translating`` 只认
    ``units``。传错字段直接报错并指出当前阶段，不做任何兜底推断。
    """
    state = tasks.get_translate_task(task_id, root)
    status = str(state.get("status") or "")

    if status == "profiling":
        # 先判错配再判缺失：只传了 units 时，说「传错字段」比说「缺 profile」更有用。
        if profile is None:
            if units is not None:
                raise ValueError(
                    "当前为 profiling 阶段，不接受 units；请改传 profile"
                    "（story_theme / narrative_focus / characters / relations）"
                )
            raise ValueError(
                "当前为 profiling 阶段，必须传 profile"
                "（story_theme / narrative_focus / characters / relations）"
            )
        if units is not None:
            raise ValueError(
                "当前为 profiling 阶段，不接受 units；请改传 profile"
                "（story_theme / narrative_focus / characters / relations）"
            )
        result = tasks.submit_profile_step(
            task_id, profile, raw_response=raw_response, root=root
        )
        # 结果已提交，此时才告知词库过期已经来不及。
        return _slim_submit({**result, "phase": "profile"})

    if status == "translating":
        if units is None:
            if profile is not None:
                raise ValueError(
                    "当前为 translating 阶段，不接受 profile；"
                    "请改传 units（每项含 unit_id 与 translation）"
                )
            raise ValueError(
                "当前为 translating 阶段，必须传 units（每项含 unit_id 与 translation）"
            )
        if profile is not None:
            raise ValueError(
                "当前为 translating 阶段，不接受 profile；"
                "请改传 units（每项含 unit_id 与 translation）"
            )
        result = tasks.submit_translate_step(
            task_id, units, force=force, raw_response=raw_response, root=root
        )
        return _slim_submit({**result, "phase": "translate"})

    if status == "completed":
        raise ValueError("任务已完成，无需继续提交")

    raise ValueError(f"当前状态 {status} 不接受提交")


TOOL_HANDLERS: dict[str, Callable[..., dict[str, Any]]] = {
    "list_translate_tasks": list_translate_tasks,
    "init_translate_task": init_translate_task,
    "next_translate_step": next_translate_step,
    "submit_translate_step": submit_translate_step,
}

# 这几个工具会写任务 JSON、翻译产物或 revision，必须跨进程串行化。
_WRITE_TOOLS = {
    "init_translate_task",
    "next_translate_step",
    "submit_translate_step",
}


def _dispatch(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ValueError(f"未知工具：{name}")
    if name in _WRITE_TOOLS:
        with mcp_write_lock(arguments.get("root")):
            return handler(**arguments)
    return handler(**arguments)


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


def _error(message: str) -> types.CallToolResult:
    """业务错误按 MCP 约定返回 isError，而不是抛异常。"""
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
    limit = _LIST_LIMIT_DEFAULT
    if name == "list_translate_tasks":
        status_filter = str(dispatch_args.pop("status", "") or "")
        keyword_filter = str(dispatch_args.pop("keyword", "") or "")
        task_id_filter = str(dispatch_args.pop("task_id", "") or "")
        try:
            limit = int(dispatch_args.pop("limit", _LIST_LIMIT_DEFAULT))
        except (TypeError, ValueError):
            limit = _LIST_LIMIT_DEFAULT
        # 过滤参数回填给 handler，避免读完再读一遍任务目录。
        dispatch_args.update(
            limit=limit,
            status=status_filter,
            keyword=keyword_filter,
            task_id=task_id_filter,
        )

    try:
        result = _dispatch(name, dispatch_args)
    except TypeError as exc:
        return _error(f"参数不匹配：{exc}")
    except (ValueError, FileNotFoundError, TimeoutError) as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"内部错误：{type(exc).__name__}: {exc}")

    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
    )


SERVER_INSTRUCTIONS = """\
CrashFever 正文翻译状态机，四个工具串成一条主线：

1. list_translate_tasks  查任务（task_id 精确查 / keyword 模糊搜 / status 按阶段过滤）
2. init_translate_task   建任务，一个源文件一个任务
3. next_translate_step   取待办：先返回整体分析（profiling），再返回逐组待译单元（translating）
4. submit_translate_step 两阶段统一提交，按任务当前 status 严格路由

工作循环：next → 完成 → submit，直到 status 变成 completed。

注意：
- profiling 阶段必须传 profile（story_theme / narrative_focus / characters / relations）；
  translating 阶段必须传 units（每项含 unit_id 与 translation）。传错字段会直接报错。
- 多代理并发时传不同的 agent_id，避免抢同一组。
- QA 硬伤只有确认规则误判时才用 force 跳过。
"""


server = Server(
    "cf-translate-mcp",
    version="1.0.0",
    title="CrashFever 正文翻译",
    description="正文翻译状态机：建任务、取待办、两阶段提交。",
    instructions=SERVER_INSTRUCTIONS,
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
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
