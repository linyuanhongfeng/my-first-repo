"""提示词注册表：5 份 rules 文件的归属、占位符契约与写回校验。"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .paths import (
    ensure_project_layout,
    get_project_root,
    last_injections_path,
    rules_dir,
)
from .revision import bump_revision

PLACEHOLDER_RE = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")
INJECTION_LIMIT = 12
INJECTION_TEXT_LIMIT = 6000
INJECTION_PREVIEW_LIMIT = 500

PROMPTS: dict[str, dict[str, Any]] = {
    "term_extraction": {
        "route": "extract",
        "title": "术语与角色提炼",
        "path": "term_extraction.md",
        "required": ["ref_glossary", "text"],
        "allowed": ["ref_glossary", "text"],
        "mcp_tools": ["init_extract_task", "next_extract_step", "submit_extract_step"],
        "output_contract": {
            "kind": "array",
            "item_fields": {
                "src": "日文原文（必需）",
                "tgt": "建议简体中文译名（必需）",
                "category": "角色 | 机制 | 专名（必需，三选一）",
                "related_characters": "string[]，仅角色可用，可省略",
                "ambiguous_reason": "string，仅多义/同名异人时输出",
            },
        },
    },
    "document_profile": {
        "route": "translate",
        "title": "剧情档案提炼",
        "path": "document_profile.md",
        "required": ["chunk_text"],
        "allowed": ["chunk_text", "known_profile"],
        "mcp_tools": ["next_translate_step", "submit_translate_step"],
        "output_contract": {
            "kind": "object",
            "fields": {
                "story_theme": "string，全篇主线基调",
                "narrative_focus": "string，本块推进焦点（说明文为空串）",
                "characters": "[{name, identity: string[], note: string[]}]",
                "relations": "string[]，形如「[角色A] 与 [角色B] …」",
            },
        },
    },
    "style_guide": {
        "route": "translate",
        "title": "文风总纲",
        "path": "style_guide.md",
        "required": [],
        "allowed": [],
        "mcp_tools": ["next_translate_step"],
        "output_contract": {"kind": "markdown", "fields": {}},
    },
    "translation": {
        "route": "translate",
        "title": "正文翻译",
        "path": "translation.md",
        "required": ["style_guide", "document_profile", "terms", "units_text"],
        "allowed": ["style_guide", "document_profile", "terms", "units_text"],
        "mcp_tools": ["next_translate_step", "submit_translate_step"],
        "output_contract": {
            "kind": "object",
            "fields": {"units": "[{unit_id, translation}]"},
        },
    },
}

PROMPT_KEYS: tuple[str, ...] = tuple(PROMPTS.keys())


def prompt_keys() -> list[str]:
    return list(PROMPTS.keys())


def get_prompt_meta(key: str) -> dict[str, Any]:
    if key not in PROMPTS:
        raise KeyError(f"未注册的提示词：{key}")
    meta = PROMPTS[key]
    return {
        "key": key,
        **meta,
        "required": list(meta["required"]),
        "allowed": list(meta["allowed"]),
    }


def prompt_path(key: str, root: str | Path | None = None) -> Path:
    meta = PROMPTS.get(key)
    if not meta:
        raise KeyError(f"未注册的提示词：{key}")
    return rules_dir(root) / meta["path"]


def read_prompt(key: str, root: str | Path | None = None) -> str:
    path = prompt_path(key, root)
    if not path.is_file():
        raise FileNotFoundError(f"缺少提示词文件：{path}")
    return path.read_text(encoding="utf-8-sig")


def _scan_placeholders(text: str) -> tuple[list[str], list[str]]:
    """扫描占位符：{{...}} 视为转义示例；其余非标识符花括号视为示例/JSON。"""
    found: list[str] = []
    mask = text.replace("{{", "\u0000").replace("}}", "\u0001")
    for match in PLACEHOLDER_RE.finditer(mask):
        name = match.group(1)
        if name not in found:
            found.append(name)
    errors: list[str] = []
    if mask.count("{") != mask.count("}"):
        errors.append(
            "花括号不配对：共 %d 个 '{'、%d 个 '}'（示例请用双花括号转义）"
            % (mask.count("{"), mask.count("}"))
        )
    return found, errors


def validate_prompt(
    key: str,
    text: str | None = None,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """校验占位符：必需缺失、未知占位符、花括号格式。"""
    meta = get_prompt_meta(key)
    body = read_prompt(key, root) if text is None else str(text)
    placeholders, errors = _scan_placeholders(body)
    required = list(meta["required"])
    allowed = set(meta["allowed"])
    missing = [name for name in required if name not in placeholders]
    unknown = [name for name in placeholders if name not in allowed]
    if missing:
        errors.append("缺少必需占位符：" + "、".join("{" + name + "}" for name in missing))
    if unknown:
        errors.append("存在未允许的占位符：" + "、".join("{" + name + "}" for name in unknown))
    warnings: list[str] = []
    for name in required:
        count = body.count("{" + name + "}")
        if count > 1:
            warnings.append("占位符 {" + name + "} 出现 %d 次" % count)
    return {
        "ok": not errors,
        "key": key,
        "title": meta["title"],
        "placeholders": placeholders,
        "required": required,
        "allowed": list(meta["allowed"]),
        "missing": missing,
        "unknown": unknown,
        "errors": errors,
        "warnings": warnings,
        "chars": len(body),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def save_prompt(
    key: str,
    text: str,
    root: str | Path | None = None,
    comment: str = "",
) -> dict[str, Any]:
    """校验通过后写回 rules/，并递增全局 revision。"""
    base = get_project_root(root)
    ensure_project_layout(base)
    result = validate_prompt(key, text, base)
    if not result["ok"]:
        raise ValueError("提示词校验未通过：" + "；".join(result["errors"]))
    path = prompt_path(key, base)
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    _atomic_write(path, normalized)
    revision = bump_revision(base)
    return {
        "ok": True,
        "key": key,
        "title": result["title"],
        "path": str(path),
        "chars": len(normalized),
        "placeholders": result["placeholders"],
        "revision": revision,
        "comment": comment,
    }


def list_prompts(root: str | Path | None = None) -> dict[str, Any]:
    base = get_project_root(root)
    rows: list[dict[str, Any]] = []
    for key in PROMPT_KEYS:
        meta = get_prompt_meta(key)
        path = prompt_path(key, base)
        try:
            text = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
        except OSError:
            text = ""
        validation = validate_prompt(key, text, base) if path.is_file() else {
            "ok": False,
            "errors": ["缺少提示词文件"],
            "missing": meta["required"],
            "unknown": [],
        }
        rows.append(
            {
                "key": key,
                "route": meta["route"],
                "title": meta["title"],
                "path": meta["path"],
                "placeholders": meta["required"],
                "required": meta["required"],
                "allowed": meta["allowed"],
                "mcp_tools": meta["mcp_tools"],
                "output_contract": meta["output_contract"],
                "chars": len(text),
                "valid": validation["ok"],
                "missing": validation.get("missing", []),
                "unknown": validation.get("unknown", []),
                "errors": validation.get("errors", []),
                "text": text,
            }
        )
    return {"prompts": rows, "count": len(rows)}


def render_prompt(
    key: str,
    values: dict[str, Any],
    root: str | Path | None = None,
) -> str:
    """按注册的占位符显式替换（{0} 等示例结构不会被误伤）。"""
    meta = get_prompt_meta(key)
    template = read_prompt(key, root)
    missing = [name for name in meta["required"] if name not in values]
    if missing:
        raise ValueError("渲染提示词缺少参数：" + "、".join(missing))
    for name in meta["allowed"]:
        if name in values:
            template = template.replace("{" + name + "}", str(values[name]))
    return template


def _load_injection_file(base: Path) -> dict[str, Any]:
    path = last_injections_path(base)
    if not path.is_file():
        return {"injections": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"injections": []}
    if not isinstance(data, dict):
        return {"injections": []}
    rows = data.get("injections")
    return {"injections": rows if isinstance(rows, list) else []}


def record_injection(
    route: str,
    prompt: str,
    tool: str,
    text: str,
    root: str | Path | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """记录最近一次实机注入样本，供前端左栏展示。"""
    base = get_project_root(root)
    ensure_project_layout(base)
    payload = _load_injection_file(base)
    body = str(text or "")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    injection = {
        "id": "inj-%s-%04d" % (datetime.now().strftime("%Y%m%d%H%M%S"), len(payload["injections"])),
        "at": now,
        "route": route,
        "prompt": prompt,
        "tool": tool,
        "chars": len(body),
        "preview": body[:INJECTION_PREVIEW_LIMIT],
        "text": body[:INJECTION_TEXT_LIMIT],
        "meta": dict(meta or {}),
    }
    rows = [injection] + payload["injections"]
    rows = rows[:INJECTION_LIMIT]
    _atomic_write(
        last_injections_path(base),
        json.dumps({"injections": rows}, ensure_ascii=False, indent=2) + "\n",
    )
    return injection


def load_last_injections(
    root: str | Path | None = None,
    limit: int = 8,
    route: str = "",
) -> dict[str, Any]:
    base = get_project_root(root)
    rows = _load_injection_file(base)["injections"]
    if route:
        rows = [row for row in rows if row.get("route") == route]
    rows = rows[: max(1, int(limit))]
    return {
        "injections": rows,
        "count": len(rows),
        "path": str(last_injections_path(base)),
    }


def injection_registry(root: str | Path | None = None) -> dict[str, Any]:
    return {
        "prompts": [
            {
                "key": key,
                "route": PROMPTS[key]["route"],
                "title": PROMPTS[key]["title"],
                "path": PROMPTS[key]["path"],
            }
            for key in PROMPT_KEYS
        ],
        "last_injections": load_last_injections(root),
    }