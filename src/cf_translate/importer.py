"""手动导入：多格式词库/草稿导入，以及收件箱原稿上传。

支持的载荷
==========

* JSON：``characters.json`` / ``terms.json`` / ``{characters, terms}``
  整包 / 通用数组 / 单个词条对象；
* CSV / TSV / Excel 粘贴：中英文表头均可（``原文,译文,分类,备注,多义,消歧指引,关联角色``）；
* 无表头粘贴：按 ``原文 → 译名 → 分类 → 备注 → 多义 → 消歧 → 关联 → 别称`` 位置解析。

所有写操作都是同目录临时文件 + ``os.replace`` 的原子写，并递增 revision；
``dry_run=True`` 只返回解析预览，绝不落盘。
"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from . import store
from .paths import (
    ensure_project_layout,
    get_project_root,
    input_extract_dir,
    input_translate_dir,
)
from .revision import bump_revision, current_revision
from .schema import (
    CATEGORIES,
    as_bool,
    as_string_list,
    clean_text,
    normalize_ambiguous,
    translation_note_of,
)

# 仅 .json / .md / .txt 文本原稿可进收件箱。
UPLOAD_SUFFIXES = (".json", ".md", ".txt")
# 词库导入支持的格式：JSON 结构化、CSV/TSV 表格、TXT 制表分隔。
# 前端拖拽区的提示必须与此保持一致，否则用户会拿被拒的格式反复尝试。
TERM_IMPORT_SUFFIXES = (".json", ".csv", ".tsv", ".txt")
# 导入只允许写入草稿区。
# release 是权威翻译约束源，只能由「并入词库」在人工审定后写入；
# 允许直接导入会绕过审定、跳过批次记录，等于取消 staging 这层物理隔离。
TARGET_STORES = ("staging",)
CONFLICT_MODES = ("skip", "merge", "overwrite")
DEFAULT_CATEGORIES = ("角色", "机制", "专名")
IMMUTABLE_FILE_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]+')
PREVIEW_LIMIT = 15
MAX_UPLOAD_NAME = 160


def _error(message: str) -> ValueError:
    return ValueError(message)


# ---------------------------------------------------------------------------
# 表头与分类
# ---------------------------------------------------------------------------

_HEADERS = {
    "src": ("src", "source", "原文", "日文", "日文原词", "日文原文", "canonical", "本名", "词条", "name"),
    "target": ("target", "tgt", "译名", "译文", "中文", "中文译名", "翻译", "translation"),
    "category": ("category", "kind", "domain", "分类", "类别", "类型", "归类"),
    "translation_note": (
        "translation_note",
        "translate_note",
        "trans_note",
        "翻译备注",
        "译注",
        "翻译提示",
        "翻译指引",
    ),
    "related": ("related", "related_character", "related_characters", "关联角色", "关联", "所属角色"),
    "aliases": ("aliases", "alias", "别称", "别名"),
    "ambiguous": ("ambiguous", "多义", "是否多义"),
    "ambiguous_reason": ("ambiguous_reason", "消歧", "消歧指引", "多义说明", "歧义说明"),
    "contexts": ("contexts", "context", "语境", "例句", "原文语境", "真实语境"),
    "status": ("status", "状态"),
}

_HEADER_LOOKUP = {
    alias: field for field, aliases in _HEADERS.items() for alias in aliases
}

_CATEGORY_MAP = {
    "角色": "角色", "人物": "角色", "character": "角色", "characters": "角色",
    "char": "角色", "alias": "角色", "role": "角色",
    "机制": "机制", "mechanism": "机制", "system": "机制", "mechanics": "机制",
    "专名": "专名", "术语": "专名", "term": "专名", "terms": "专名",
    "proper": "专名", "proper_noun": "专名", "name": "专名", "noun": "专名",
}

_DELIMITER_RE = re.compile(r"\t| {2,}")


def coerce_category(value: Any, default: str = "专名") -> str:
    text = clean_text(value)
    if not text:
        return default
    lowered = text.lower()
    mapped = _CATEGORY_MAP.get(lowered)
    if mapped:
        return mapped
    for keyword, category in _CATEGORY_MAP.items():
        if keyword in lowered or keyword in text:
            return category
    if default in CATEGORIES:
        return default
    return "专名"


def coerce_default_category(value: Any) -> str:
    category = coerce_category(value, "机制")
    return category if category in CATEGORIES else "机制"


def _cell(row: dict[str, Any], field: str) -> str:
    for key in _HEADERS[field]:
        value = row.get(key)
        if value not in (None, ""):
            if isinstance(value, (list, dict)):
                continue
            return clean_text(value)
    return ""


def _looks_like_row(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    return any(key in value for key in ("src", "source", "原文", "日文原词", "canonical", "本名", "target", "译名"))


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def store_loads_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON 解析失败：{error.msg}（第 {error.lineno} 行）") from error


def _json_source(payload: Any) -> tuple[list[tuple[dict[str, Any], str]], str]:
    if isinstance(payload, list):
        return [(row, "") for row in payload if isinstance(row, dict)], "json:array"
    if not isinstance(payload, dict):
        raise _error("JSON 词库必须是数组或对象")
    typed: list[tuple[dict[str, Any], str]] = []
    hints: list[str] = []
    for key, hint in (("characters", "character"), ("terms", "term"), ("candidates", "candidate"), ("aliases", "alias")):
        rows = payload.get(key)
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict):
                    typed.append((row, hint))
                    hints.append(hint)
    if typed:
        unique = set(hints)
        return typed, "json:mixed" if len(unique) > 1 else f"json:{next(iter(unique))}"
    for key in ("items", "rows", "data", "list"):
        rows = payload.get(key)
        if isinstance(rows, list):
            return [(row, "") for row in rows if isinstance(row, dict)], "json:array"
    if _looks_like_row(payload):
        return [(payload, "")], "json:record"
    raise _error("无法识别的 JSON 结构（缺少 characters / terms / candidates / 数组）")


# ---------------------------------------------------------------------------
# 分隔文本（CSV / TSV / Excel 粘贴）
# ---------------------------------------------------------------------------


def _split_cells(line: str, delimiter: str) -> list[str]:
    if delimiter:
        return [cell.strip() for cell in next(csv.reader([line], delimiter=delimiter))]
    return [cell.strip() for cell in _DELIMITER_RE.split(line)]


def _detect_delimiter(first_line: str) -> tuple[str, str]:
    if "\t" in first_line:
        return "\t", "tsv"
    if first_line.count("|") >= 2:
        return "|", "text:pipe"
    if "," in first_line:
        return ",", "csv"
    if "  " in first_line:
        return "", "excel_paste"
    return "", "text:whitespace"


_POSITIONAL_FIELDS = (
    "src",
    "target",
    "category",
    "translation_note",
    "ambiguous",
    "ambiguous_reason",
    "related",
    "aliases",
    "contexts",
)

# 语境在一格内用这些分隔符拆分（Excel 单格无法换行时的常用写法）。
_CONTEXT_SPLIT_RE = re.compile(r"\s*(?:\|\||｜｜|\n|；;)\s*")


def _text_source(text: str) -> tuple[list[dict[str, Any]], str]:
    lines = [line for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        raise _error("导入文本为空")
    delimiter, fmt = _detect_delimiter(lines[0])
    header_cells = _split_cells(lines[0], delimiter)
    mapping: dict[int, str] = {}
    for index, cell in enumerate(header_cells):
        field = _HEADER_LOOKUP.get(clean_text(cell).lower()) or _HEADER_LOOKUP.get(clean_text(cell))
        if field:
            mapping[index] = field
    has_header = "src" in mapping.values() and (
        "target" in mapping.values() or "category" in mapping.values()
    )
    body = lines[1:] if has_header else lines
    rows: list[dict[str, Any]] = []
    for line in body:
        cells = _split_cells(line, delimiter)
        if not cells or not any(cells):
            continue
        if has_header:
            row = {
                field: cells[index]
                for index, field in mapping.items()
                if index < len(cells)
            }
        else:
            row = {
                field: cells[index]
                for index, field in enumerate(_POSITIONAL_FIELDS)
                if index < len(cells)
            }
        row.setdefault("source_format", fmt)
        rows.append(row)
    return rows, fmt


# ---------------------------------------------------------------------------
# 记录归一
# ---------------------------------------------------------------------------


def _alias_entries(raw: Any, default_target: str = "") -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    items: list[Any]
    if isinstance(raw, dict):
        items = [raw]
    elif isinstance(raw, str):
        items = [piece for piece in re.split(r"[,，、;；|/]+", raw) if piece.strip()]
    elif isinstance(raw, list):
        items = raw
    else:
        items = []
    for item in items:
        if isinstance(item, dict):
            src = clean_text(item.get("src") or item.get("source") or item.get("name"))
            if not src:
                continue
            entries.append(
                {
                    "src": src,
                    "target": clean_text(item.get("target") or item.get("tgt")) or default_target,
                }
            )
        else:
            text = clean_text(item)
            if not text:
                continue
            src = text
            if ":" in text or "：" in text:
                src, _, _ = re.split(r"[:：]", text, maxsplit=1)
            if not clean_text(src):
                continue
            entries.append(
                {
                    "src": clean_text(src),
                    "target": default_target,
                }
            )
    unique: dict[str, dict[str, str]] = {}
    for entry in entries:
        unique.setdefault(entry["src"], entry)
    return list(unique.values())


def _split_names(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items: list[Any] = list(raw)
    else:
        items = [piece for piece in re.split(r"[,，、;；|/]+", clean_text(raw)) if piece.strip()]
    names: list[str] = []
    for item in items:
        if isinstance(item, dict):
            text = clean_text(item.get("src") or item.get("canonical") or item.get("name"))
        else:
            text = clean_text(item)
        if text and text not in names:
            names.append(text)
    return names


def _context_entries(raw: Any) -> list[str]:
    """语境例句：数组原样保留，单格文本按 || / ｜｜ / 换行 / 分号拆分。

    语境只供人工核对，不参与匹配与注入，导入时不做任何清洗或去噪。
    """
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        items: list[Any] = list(raw)
    else:
        text = str(raw or "").strip()
        if not text:
            return []
        items = _CONTEXT_SPLIT_RE.split(text)
    contexts: list[str] = []
    for item in items:
        text = clean_text(item)
        if text and text not in contexts:
            contexts.append(text)
    return contexts


def _record(row: dict[str, Any], hint: str, default_category: str) -> dict[str, Any]:
    src = _cell(row, "src")
    target = _cell(row, "target")
    raw_category = _cell(row, "category") or row.get("category") or row.get("domain")
    category = coerce_category(raw_category, default_category)
    if hint in {"character", "alias"}:
        category = "角色"
    elif hint == "term" and category == "角色":
        category = "专名"
    elif hint == "candidate" and not raw_category and not clean_text(row.get("category")):
        category = coerce_category(row.get("related"), default_category)
    related = [
        name
        for name in _split_names(
            row.get("related")
            or row.get("related_character")
            or row.get("related_characters")
            or row.get("关联角色")
        )
        if name and name != src
    ]
    aliases = _alias_entries(row.get("aliases") or row.get("alias") or row.get("别称"), target)
    if category != "角色":
        related = []
        aliases = []
    ambiguous, ambiguous_reason = normalize_ambiguous(
        {
            "ambiguous": row.get("ambiguous"),
            "ambiguous_reason": _cell(row, "ambiguous_reason"),
        }
    )
    if not ambiguous:
        # 非多义词条不得携带消歧说明。
        ambiguous_reason = ""
    return {
        "category": category,
        "src": src,
        "target": target,
        "aliases": aliases,
        "related": related,
        "ambiguous": ambiguous,
        "ambiguous_reason": ambiguous_reason,
        "translation_note": _cell(row, "translation_note"),
        "contexts": _context_entries(
            row.get("contexts") or row.get("context") or row.get("语境") or row.get("例句")
        ),
        "status": _cell(row, "status"),
    }


def _parse_payload(
    payload: Any, default_category: str
) -> tuple[list[dict[str, Any]], str, list[str]]:
    warnings: list[str] = []
    if isinstance(payload, (dict, list)):
        rows, fmt = _json_source(payload)
    else:
        text = str(payload or "").strip()
        if not text:
            raise _error("导入内容为空")
        if text.startswith("[") or text.startswith("{"):
            rows, fmt = _json_source(store_loads_json(text))
        else:
            text_rows, fmt = _text_source(text)
            rows = [(row, "") for row in text_rows]
    records: list[dict[str, Any]] = []
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for row, hint in rows:  # type: ignore[misc]
        record = _record(row, hint, default_category)
        if not record["src"]:
            warnings.append("存在缺少原文（src / canonical）的行，已跳过")
            continue
        key = (record["category"], clean_text(record["src"]))
        if key in seen:
            current = seen[key]
            if not current["target"]:
                current["target"] = record["target"]
            existing_alias = {alias["src"] for alias in current["aliases"]}
            for alias in record["aliases"]:
                if alias["src"] not in existing_alias:
                    current["aliases"].append(alias)
            if record.get("translation_note") and not current.get("translation_note"):
                current["translation_note"] = record["translation_note"]
            warnings.append(f"同一文件内重复词条已合并：{record['src']}")
            continue
        seen[key] = record
        records.append(record)
    if not records:
        raise _error("没有解析到有效词条：" + "；".join(warnings[:3] or ["内容格式无法识别"]))
    return records, fmt, warnings


# ---------------------------------------------------------------------------
# 冲突策略
# ---------------------------------------------------------------------------


def _empty(value: Any) -> bool:
    return value in (None, "", [], {})


def _merge_release_term(existing: dict[str, Any], record: dict[str, Any]) -> dict[str, Any] | None:
    patch: dict[str, Any] = {
        "src": record["src"],
        "old_src": clean_text(existing.get("src")),
        "target": clean_text(existing.get("target")),
        "domain": clean_text(existing.get("domain")) or record["category"],
        "translation_note": clean_text(existing.get("translation_note")),
        "ambiguous": bool(existing.get("ambiguous")),
        "ambiguous_reason": clean_text(existing.get("ambiguous_reason")),
    }
    changed = False
    if _empty(existing.get("target")) and record["target"]:
        patch["target"] = record["target"]
        changed = True
    if _empty(existing.get("translation_note")) and record.get("translation_note"):
        patch["translation_note"] = record["translation_note"]
        changed = True
    if record["ambiguous"] and not existing.get("ambiguous"):
        patch["ambiguous"] = True
        patch["ambiguous_reason"] = record["ambiguous_reason"]
        changed = True
    elif existing.get("ambiguous") and _empty(existing.get("ambiguous_reason")) and record["ambiguous_reason"]:
        patch["ambiguous_reason"] = record["ambiguous_reason"]
        changed = True
    return patch if changed else None


def _merge_release_character(
    existing: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any] | None:
    patch: dict[str, Any] = {
        "canonical": clean_text(existing.get("canonical")),
        "old_canonical": clean_text(existing.get("canonical")),
        "target": clean_text(existing.get("target")),
        "translation_note": clean_text(existing.get("translation_note")),
        "ambiguous": bool(existing.get("ambiguous")),
        "ambiguous_reason": clean_text(existing.get("ambiguous_reason")),
    }
    changed = False
    if _empty(existing.get("target")) and record["target"]:
        patch["target"] = record["target"]
        changed = True
    if _empty(existing.get("translation_note")) and record.get("translation_note"):
        patch["translation_note"] = record["translation_note"]
        changed = True
    if record["ambiguous"] and not existing.get("ambiguous"):
        patch["ambiguous"] = True
        patch["ambiguous_reason"] = record["ambiguous_reason"]
        changed = True
    aliases = [dict(alias) for alias in existing.get("aliases") or [] if isinstance(alias, dict)]
    known = {clean_text(alias.get("src")) for alias in aliases}
    for alias in record["aliases"]:
        if alias["src"] not in known and alias["src"] != patch["canonical"]:
            aliases.append(
                {
                    "src": alias["src"],
                    "target": alias["target"],
                    "translation_note": translation_note_of(alias),
                }
            )
            changed = True
    if changed:
        patch["aliases"] = aliases
    return patch if changed else None


def _overwrite_character(existing: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    canonical = clean_text(existing.get("canonical"))
    aliases = [dict(alias) for alias in existing.get("aliases") or [] if isinstance(alias, dict)]
    known = {clean_text(alias.get("src")): alias for alias in aliases}
    for alias in record["aliases"]:
        if alias["src"] == canonical:
            continue
        known[alias["src"]] = {
            "src": alias["src"],
            "target": alias["target"] or record["target"] or canonical,
            "kind": alias["kind"] or "简称",
            "translation_note": translation_note_of(alias),
        }
    return {
        "canonical": canonical,
        "old_canonical": canonical,
        "target": record["target"] or clean_text(existing.get("target")) or canonical,
        "aliases": list(known.values()),
        "translation_note": record.get("translation_note")
        or clean_text(existing.get("translation_note")),
        "ambiguous": record["ambiguous"] or bool(existing.get("ambiguous")),
        "ambiguous_reason": record["ambiguous_reason"]
        or clean_text(existing.get("ambiguous_reason")),
    }


# ---------------------------------------------------------------------------
# 落盘
# ---------------------------------------------------------------------------


def _staging_alias_row(record: dict[str, Any], canonical: str, alias: dict[str, str]) -> dict[str, Any]:
    return {
        "category": "角色",
        "src": alias["src"],
        "target": alias["target"] or record["target"],
        "related": [canonical],
        "ambiguous": False,
        "ambiguous_reason": "",
        "translation_note": translation_note_of(alias) or translation_note_of(record),
        "status": record["status"] or "pending",
    }


def _apply_staging(
    records: list[dict[str, Any]],
    conflict_mode: str,
    dry_run: bool,
    doc_name: str,
    root: str | Path | None,
) -> dict[str, Any]:
    existing = {
        (clean_text(row.get("category")), clean_text(row.get("src"))): row
        for row in store.load_staging(root)["candidates"]
    }
    added = updated = skipped = aliases_added = 0
    to_append: list[dict[str, Any]] = []
    to_update: list[dict[str, Any]] = []
    added_keys: set[tuple[str, str]] = set()
    actions: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        expanded: list[dict[str, Any]] = [
            {
                "category": record["category"],
                "src": record["src"],
                "target": record["target"],
                "related": record["related"],
                "ambiguous": record["ambiguous"],
                "ambiguous_reason": record["ambiguous_reason"],
                "translation_note": record.get("translation_note", ""),
                "contexts": record.get("contexts") or [],
                "status": record["status"] or "pending",
            }
        ]
        for alias in record["aliases"]:
            expanded.append(_staging_alias_row(record, record["src"], alias))
        record_action = "added"
        for item in expanded:
            key = (item["category"], clean_text(item["src"]))
            is_alias = bool(item.get("related")) and item["src"] != (item["related"] or [""])[0]
            current = existing.get(key)
            if current is None:
                to_append.append({**item, "source_doc": doc_name})
                if is_alias:
                    aliases_added += 1
                elif key not in added_keys:
                    added_keys.add(key)
                    added += 1
                continue
            if conflict_mode == "skip":
                skipped += 1
                record_action = "skipped"
                skipped_items.append({"index": index, "src": item["src"], "category": item["category"], "reason": "已存在，按 skip 跳过"})
                continue
            patch: dict[str, Any] = {"id": current.get("id")}
            if conflict_mode == "overwrite":
                patch.update(
                    {
                        "target": item["target"] or clean_text(current.get("target")),
                        "related": item["related"] or current.get("related") or [],
                        "ambiguous": item["ambiguous"],
                        "ambiguous_reason": item["ambiguous_reason"],
                        "translation_note": item.get("translation_note")
                        or clean_text(current.get("translation_note")),
                        "contexts": item.get("contexts") or current.get("contexts") or [],
                        "status": item["status"],
                    }
                )
            else:  # merge：仅补空字段
                for field in (
                    "target",
                    "ambiguous_reason",
                    "translation_note",
                ):
                    if _empty(current.get(field)) and item.get(field):
                        patch[field] = item[field]
                if _empty(current.get("related")) and item.get("related"):
                    patch["related"] = item["related"]
                # 语境只补不覆盖：合并已有与导入的例句，去重保序。
                merged_contexts = list(current.get("contexts") or [])
                for context in item.get("contexts") or []:
                    if context not in merged_contexts:
                        merged_contexts.append(context)
                if merged_contexts != list(current.get("contexts") or []):
                    patch["contexts"] = merged_contexts
                if item["ambiguous"] and not current.get("ambiguous"):
                    patch["ambiguous"] = True
                    patch["ambiguous_reason"] = item["ambiguous_reason"] or clean_text(
                        current.get("ambiguous_reason")
                    )
                if len(patch) == 1:
                    skipped += 1
                    record_action = "skipped"
                    skipped_items.append({"index": index, "src": item["src"], "category": item["category"], "reason": "无空字段可补，按 merge 跳过"})
                    continue
            to_update.append(patch)
            updated += 1
            record_action = "updated" if record_action == "added" else record_action
        actions.append({"index": index, "src": record["src"], "action": record_action})
    if dry_run:
        return {
            "added": added,
            "updated": updated,
            "skipped": skipped,
            "aliases_added": aliases_added,
            "merged": 0,
            "actions": actions,
            "skipped_items": skipped_items,
        }
    if to_append:
        store.append_candidates(to_append, doc_name=doc_name, root=root, apply_noise=False)
    errors: list[str] = []
    if to_update:
        result = store.update_candidates(to_update, root)
        errors = list(result.get("errors") or [])
        updated = int(result.get("updated") or 0)
    return {
        "added": added,
        "updated": updated,
        "skipped": skipped,
        "aliases_added": aliases_added,
        "merged": 0,
        "actions": actions,
        "skipped_items": skipped_items,
        "errors": errors,
    }


def _apply_release(
    records: list[dict[str, Any]],
    conflict_mode: str,
    dry_run: bool,
    root: str | Path | None,
) -> dict[str, Any]:
    """直接写入 data/release 的导入实现。

    **已停用**：``import_terms`` 只接受 ``target_store="staging"``，
    release 必须由「并入词库」在人工审定后写入。保留函数体仅为历史参考，
    不要在新代码里调用它——绕过 staging 会取消物理隔离。
    """
    release = store.load_release(root)
    characters = {clean_text(row.get("canonical")): row for row in release["characters"]}
    terms = {clean_text(row.get("src")): row for row in release["terms"]}
    added = updated = skipped = aliases_added = 0
    errors: list[str] = []
    actions: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []

    def reload() -> None:
        nonlocal characters, terms
        fresh = store.load_release(root)
        characters = {clean_text(row.get("canonical")): row for row in fresh["characters"]}
        terms = {clean_text(row.get("src")): row for row in fresh["terms"]}

    for index, record in enumerate(records, start=1):
        category = record["category"]
        src = clean_text(record["src"])
        action = "added"
        if category == "角色" and record["related"]:
            canonical = clean_text(record["related"][0])
            existing = characters.get(canonical)
            if existing is None:
                skipped += 1
                action = "skipped"
                errors.append(f"别称 {src} 的关联角色 {canonical} 不存在，已跳过")
                skipped_items.append({"index": index, "src": src, "category": category, "reason": "关联角色不存在"})
                actions.append({"index": index, "src": src, "action": action})
                continue
            aliases = [dict(alias) for alias in existing.get("aliases") or [] if isinstance(alias, dict)]
            known = {clean_text(alias.get("src")): alias for alias in aliases}
            if src in known:
                if conflict_mode == "skip" or not record["target"]:
                    skipped += 1
                    action = "skipped"
                else:
                    known[src]["target"] = record["target"]
                    updated += 1
                    action = "updated"
            else:
                known[src] = {
                    "src": src,
                    "target": record["target"]
                    or clean_text(existing.get("target"))
                    or canonical,
                    "translation_note": record.get("translation_note", ""),
                }
                added += 1
                aliases_added += 1
                action = "added"
            if action != "skipped" and not dry_run:
                try:
                    store.save_release_character(
                        {"canonical": canonical, "aliases": list(known.values())}, root
                    )
                    reload()
                except ValueError as error:
                    errors.append(f"{src}: {error}")
                    action = "skipped"
            actions.append({"index": index, "src": src, "action": action})
            continue

        if category == "角色":
            existing = characters.get(src)
            if existing is not None and conflict_mode == "skip":
                skipped += 1
                skipped_items.append({"index": index, "src": src, "category": category, "reason": "角色已存在，按 skip 跳过"})
                actions.append({"index": index, "src": src, "action": "skipped"})
                continue
            payload: dict[str, Any]
            if existing is None:
                if not clean_text(record.get("target")):
                    skipped += 1
                    skipped_items.append(
                        {
                            "index": index,
                            "src": src,
                            "category": category,
                            "reason": "缺少译名 target，未写入",
                        }
                    )
                    actions.append({"index": index, "src": src, "action": "skipped"})
                    continue
                payload = {
                    "canonical": src,
                    "target": record["target"],
                    "aliases": record["aliases"],
                    "translation_note": record.get("translation_note", ""),
                    "ambiguous": record["ambiguous"],
                    "ambiguous_reason": record["ambiguous_reason"],
                }
                if not dry_run:
                    try:
                        store.save_release_character(payload, root)
                        reload()
                    except ValueError as error:
                        errors.append(f"{src}: {error}")
                        skipped += 1
                        actions.append({"index": index, "src": src, "action": "skipped"})
                        continue
                added += 1
                aliases_added += len(record["aliases"])
                action = "added"
            else:
                patch = (
                    _overwrite_character(existing, record)
                    if conflict_mode == "overwrite"
                    else _merge_release_character(existing, record)
                )
                if patch is None:
                    skipped += 1
                    skipped_items.append({"index": index, "src": src, "category": category, "reason": "无空字段可补，按 merge 跳过"})
                    actions.append({"index": index, "src": src, "action": "skipped"})
                    continue
                if not dry_run:
                    try:
                        store.save_release_character(patch, root)
                        reload()
                    except ValueError as error:
                        errors.append(f"{src}: {error}")
                        skipped += 1
                        actions.append({"index": index, "src": src, "action": "skipped"})
                        continue
                updated += 1
                action = "updated"
            actions.append({"index": index, "src": src, "action": action})
            continue

        existing_term = terms.get(src)
        if existing_term is not None and conflict_mode == "skip":
            skipped += 1
            skipped_items.append({"index": index, "src": src, "category": category, "reason": "术语已存在，按 skip 跳过"})
            actions.append({"index": index, "src": src, "action": "skipped"})
            continue
        if existing_term is None:
            if not clean_text(record.get("target")):
                skipped += 1
                skipped_items.append(
                    {
                        "index": index,
                        "src": src,
                        "category": category,
                        "reason": "缺少译名 target，未写入",
                    }
                )
                actions.append({"index": index, "src": src, "action": "skipped"})
                continue
            payload = {
                "src": src,
                "target": record["target"],
                "domain": category,
                "ambiguous": record["ambiguous"],
                "ambiguous_reason": record["ambiguous_reason"],
                "translation_note": record.get("translation_note", ""),
            }
            if not dry_run:
                try:
                    store.save_release_term(payload, root)
                    reload()
                except ValueError as error:
                    errors.append(f"{src}: {error}")
                    skipped += 1
                    actions.append({"index": index, "src": src, "action": "skipped"})
                    continue
            added += 1
            actions.append({"index": index, "src": src, "action": "added"})
            continue
        if conflict_mode == "overwrite":
            payload = {
                "src": src,
                "old_src": clean_text(existing_term.get("src")),
                "target": record["target"] or clean_text(existing_term.get("target")),
                "domain": category,
                "ambiguous": record["ambiguous"],
                "ambiguous_reason": record["ambiguous_reason"],
                "translation_note": record.get("translation_note")
                or clean_text(existing_term.get("translation_note")),
            }
        else:
            patch = _merge_release_term(existing_term, record)
            if patch is None:
                skipped += 1
                skipped_items.append({"index": index, "src": src, "category": category, "reason": "无空字段可补，按 merge 跳过"})
                actions.append({"index": index, "src": src, "action": "skipped"})
                continue
            payload = patch
        if not dry_run:
            try:
                store.save_release_term(payload, root)
                reload()
            except ValueError as error:
                errors.append(f"{src}: {error}")
                skipped += 1
                actions.append({"index": index, "src": src, "action": "skipped"})
                continue
        updated += 1
        actions.append({"index": index, "src": src, "action": "updated"})
    return {
        "added": added,
        "updated": updated,
        "skipped": skipped,
        "aliases_added": aliases_added,
        "merged": 0,
        "actions": actions,
        "skipped_items": skipped_items,
        "errors": errors,
    }


def import_terms(
    payload: Any,
    target_store: str = "staging",
    conflict_mode: str = "skip",
    default_category: str = "专名",
    dry_run: bool = False,
    root: str | Path | None = None,
    doc_name: str = "",
) -> dict[str, Any]:
    """导入词库 / 草稿：返回解析统计、前 15 条预览与跳过原因。"""

    base = get_project_root(root)
    ensure_project_layout(base)
    target_store = clean_text(target_store) or "staging"
    if target_store == "release":
        raise _error(
            "导入不能直写翻译词库（release）：release 只能由「并入词库」在人工审定后写入。"
            "请导入到待确认草稿（staging），审定后再并入。"
        )
    if target_store not in TARGET_STORES:
        raise _error(f"target_store 必须为 {' / '.join(TARGET_STORES)}")
    conflict_mode = clean_text(conflict_mode) or "skip"
    if conflict_mode not in CONFLICT_MODES:
        raise _error(f"conflict_mode 必须为 {' / '.join(CONFLICT_MODES)}")
    default_category = coerce_default_category(default_category)
    if default_category not in CATEGORIES:
        raise _error(f"default_category 必须为 {' / '.join(CATEGORIES)}")

    records, source_format, warnings = _parse_payload(payload, default_category)
    # target_store 已在入口校验为 staging，这里只剩草稿一条路径。
    result = _apply_staging(records, conflict_mode, dry_run, doc_name, base)

    counts = {category: 0 for category in CATEGORIES}
    for record in records:
        counts[record["category"]] = counts.get(record["category"], 0) + 1
    action_by_index = {item["index"]: item["action"] for item in result.get("actions") or []}
    preview = []
    for index, record in enumerate(records[:PREVIEW_LIMIT], start=1):
        preview.append(
            {
                "index": index,
                "action": action_by_index.get(index, "added"),
                "category": record["category"],
                "kind": "character" if record["category"] == "角色" else "term",
                "src": record["src"],
                "target": record["target"],
                "translation_note": record.get("translation_note", ""),
                "ambiguous": record["ambiguous"],
                "ambiguous_reason": record["ambiguous_reason"],
                "related": record["related"],
                "aliases": [alias["src"] for alias in record["aliases"]],
                "context_count": len(record.get("contexts") or []),
            }
        )
    errors = list(result.get("errors") or [])
    return {
        "ok": True,
        "dry_run": bool(dry_run),
        "target_store": target_store,
        "store": target_store,
        "conflict_mode": conflict_mode,
        "default_category": default_category,
        "format": source_format,
        "source_format": source_format,
        "total": len(records),
        "parsed": len(records),
        "counts": counts,
        "added": int(result.get("added", 0)),
        "created": int(result.get("added", 0)),
        "updated": int(result.get("updated", 0)),
        "skipped": int(result.get("skipped", 0)),
        "aliases_added": int(result.get("aliases_added", 0)),
        "merged": int(result.get("merged", 0)),
        "preview": preview,
        "preview_total": len(records),
        "skipped_items": (result.get("skipped_items") or [])[:100],
        "warnings": warnings + errors,
        "errors": errors,
        "revision": current_revision(base),
    }


# ---------------------------------------------------------------------------
# 收件箱
# ---------------------------------------------------------------------------

INBOX_LABELS = {"to_extract": "待提炼", "to_translate": "待翻译"}


def _inbox_dir(target: str, root: str | Path | None) -> tuple[str, Path]:
    normalized = clean_text(target).lower()
    if normalized in {"to_extract", "extract", "terms", "to-extract"}:
        return "to_extract", input_extract_dir(root)
    if normalized in {"to_translate", "translate", "to-translate"}:
        return "to_translate", input_translate_dir(root)
    raise _error(f"非法上传目标：{target}（仅 to_extract / to_translate）")


def safe_upload_name(name: Any) -> str:
    raw = str(name or "").strip()
    if not raw:
        raise _error("文件名不能为空")
    if "\x00" in raw:
        raise _error("文件名包含非法字符")
    if "/" in raw or "\\" in raw or ".." in raw:
        raise _error(f"非法文件名（疑似路径穿越）：{raw}")
    candidate = Path(raw).name
    if candidate != raw:
        raise _error(f"非法文件名（疑似路径穿越）：{raw}")
    if candidate.startswith("."):
        raise _error(f"非法文件名（不允许隐藏文件）：{candidate}")
    if len(candidate) > MAX_UPLOAD_NAME:
        raise _error(f"文件名过长（最多 {MAX_UPLOAD_NAME} 字符）：{candidate}")
    suffix = Path(candidate).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        supported = " / ".join(UPLOAD_SUFFIXES)
        raise _error(f"仅支持 {supported} 原稿：{candidate}（当前为 {suffix or '无扩展名'}）")
    if IMMUTABLE_FILE_CHARS.search(candidate):
        raise _error(f"文件名包含非法字符：{candidate}")
    return candidate


def _unique_inbox_name(folder: Path, name: str) -> tuple[str, bool]:
    """同名文件自动递增命名：``story.md`` → ``story (1).md``。"""

    candidate = name
    stem = Path(name).stem
    suffix = Path(name).suffix
    index = 0
    while (folder / candidate).exists():
        index += 1
        candidate = f"{stem} ({index}){suffix}"
    return candidate, index > 0


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _file_rows(folder: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not folder.is_dir():
        return rows
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() not in UPLOAD_SUFFIXES:
            continue
        stat = path.stat()
        rows.append(
            {
                "name": path.name,
                "relative": path.relative_to(folder).as_posix(),
                "suffix": path.suffix.lower(),
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds"),
            }
        )
    return rows


def list_inbox_files(root: str | Path | None = None) -> dict[str, Any]:
    base = get_project_root(root)
    ensure_project_layout(base)
    folders: dict[str, Any] = {}
    for key, folder in (("to_extract", input_extract_dir(base)), ("to_translate", input_translate_dir(base))):
        files = _file_rows(folder)
        folders[key] = {
            "label": INBOX_LABELS[key],
            "folder": str(folder),
            "path": str(folder),
            "files": files,
            "count": len(files),
            "total_bytes": sum(int(item["size"]) for item in files),
        }
    return {
        "ok": True,
        "supported_suffixes": list(UPLOAD_SUFFIXES),
        "folders": folders,
        "to_extract": folders["to_extract"],
        "to_translate": folders["to_translate"],
        "counts": {
            "to_extract": folders["to_extract"]["count"],
            "to_translate": folders["to_translate"]["count"],
        },
        "count": folders["to_extract"]["count"] + folders["to_translate"]["count"],
        "revision": current_revision(base),
    }


def _inbox_task_index(key: str, base: Path) -> dict[str, Any]:
    """收集现有进度档案：相对路径 → 任务 id，目录名 → 任务 id 列表。"""
    from . import tasks as tasks_module

    listing = (
        tasks_module.list_extract_tasks(base)
        if key == "to_extract"
        else tasks_module.list_translate_tasks(base)
    )
    by_file: dict[str, str] = {}
    by_dir: dict[str, list[str]] = {}
    for task in listing.get("tasks") or []:
        task_id = str(task.get("task_id") or "")
        if not task_id:
            continue
        for rel in task.get("source_files") or []:
            text = clean_text(rel).replace("\\", "/").lstrip("./")
            if not text:
                continue
            by_file.setdefault(text, task_id)
            head = text.split("/", 1)
            if len(head) == 2 and head[0]:
                by_dir.setdefault(head[0], []).append(task_id)
    return {"by_file": by_file, "by_dir": by_dir}


def _inbox_dir_summary(
    folder: Path, directory: Path, index: dict[str, Any]
) -> dict[str, Any]:
    count = 0
    total_bytes = 0
    for path in directory.rglob("*"):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            parts = path.relative_to(directory).parts
        except ValueError:
            parts = (path.name,)
        if any(part.startswith(".") for part in parts):
            continue
        if path.suffix.lower() not in UPLOAD_SUFFIXES:
            continue
        count += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            pass
    return {
        "name": directory.name,
        "path": directory.relative_to(folder).as_posix(),
        "file_count": count,
        "total_bytes": total_bytes,
        "existing_tasks": sorted(set(index["by_dir"].get(directory.name) or [])),
    }


def _inbox_file_rows(
    folder: Path,
    directory: Path,
    keyword: str = "",
    limit: int = 80,
    recursive: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    needle = clean_text(keyword).casefold()
    matched: list[dict[str, Any]] = []
    iterator = directory.rglob("*") if recursive else directory.glob("*")
    for path in sorted(iterator):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            parts = path.relative_to(directory).parts
        except ValueError:
            parts = (path.name,)
        if any(part.startswith(".") for part in parts):
            continue
        if path.suffix.lower() not in UPLOAD_SUFFIXES:
            continue
        relative = path.relative_to(folder).as_posix()
        if needle and needle not in path.name.casefold() and needle not in relative.casefold():
            continue
        try:
            stat = path.stat()
            size = stat.st_size
            modified = (
                datetime.fromtimestamp(stat.st_mtime)
                .astimezone()
                .isoformat(timespec="seconds")
            )
        except OSError:
            size = 0
            modified = ""
        matched.append(
            {
                "name": path.name,
                "relative": relative,
                "size": size,
                "modified": modified,
            }
        )
    return matched[: max(1, int(limit or 80))], len(matched)


def list_inbox_tree(
    target: str = "",
    subdir: str = "",
    keyword: str = "",
    limit: int = 80,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """收件箱目录树：顶层子目录 + 根目录散放文件，可按目录/关键词下钻。"""
    base = get_project_root(root)
    ensure_project_layout(base)
    wanted = clean_text(target).lower()
    if wanted in {"", "all", "*"}:
        keys = ["to_extract", "to_translate"]
    else:
        keys = [_inbox_dir(target, base)[0]]
    scope = clean_text(subdir)
    payload: dict[str, Any] = {
        "ok": True,
        "target": keys[0] if len(keys) == 1 else "",
        "targets": keys,
        "supported_suffixes": list(UPLOAD_SUFFIXES),
    }
    for key in keys:
        folder = input_extract_dir(base) if key == "to_extract" else input_translate_dir(base)
        index = _inbox_task_index(key, base)
        dirs: list[dict[str, Any]] = []
        root_files: list[dict[str, Any]] = []
        if folder.is_dir():
            for child in sorted(folder.iterdir(), key=lambda item: item.name):
                if child.is_dir() and not child.name.startswith("."):
                    dirs.append(_inbox_dir_summary(folder, child, index))
                elif child.is_file() and not child.name.startswith("."):
                    if child.suffix.lower() not in UPLOAD_SUFFIXES:
                        continue
                    relative = child.relative_to(folder).as_posix()
                    try:
                        stat = child.stat()
                        size = stat.st_size
                        modified = (
                            datetime.fromtimestamp(stat.st_mtime)
                            .astimezone()
                            .isoformat(timespec="seconds")
                        )
                    except OSError:
                        size = 0
                        modified = ""
                    root_files.append(
                        {
                            "name": child.name,
                            "relative": relative,
                            "size": size,
                            "modified": modified,
                            "existing_task_id": index["by_file"].get(relative, ""),
                        }
                    )
        block: dict[str, Any] = {
            "label": INBOX_LABELS[key],
            "folder": str(folder),
            "dirs": dirs,
            "root_files": root_files,
            "dir_count": len(dirs),
            "root_file_count": len(root_files),
            "total_files": sum(int(item["file_count"]) for item in dirs)
            + len(root_files),
        }
        if key == keys[0] or scope or clean_text(keyword):
            target_dir: Path | None
            if scope == "__root__":
                target_dir = folder
                recursive = False
            elif scope:
                candidate = (folder / scope).resolve()
                try:
                    candidate.relative_to(folder.resolve())
                except ValueError:
                    raise _error(f"非法子目录：{scope}")
                if not candidate.is_dir():
                    raise _error(f"子目录不存在：{scope}")
                target_dir = candidate
                recursive = True
            else:
                target_dir = folder
                # 仅给关键词时全树搜索，方便在上万原稿中定位文件
                recursive = bool(clean_text(keyword))
            if target_dir is not None:
                files, total = _inbox_file_rows(
                    folder, target_dir, keyword=keyword, limit=limit, recursive=recursive
                )
                for row in files:
                    row["existing_task_id"] = index["by_file"].get(row["relative"], "")
                block["scope"] = scope or "__root__"
                block["files"] = files
                block["total_matched"] = total
                block["truncated"] = total > len(files)
            else:
                block["files"] = []
                block["total_matched"] = 0
                block["truncated"] = False
        payload[key] = block
    payload["revision"] = current_revision(base)
    return payload


def upload_inbox_files(
    target: str,
    files: Any,
    overwrite: bool = False,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """把文本原稿写入 ``input/to_extract`` 或 ``input/to_translate``。

    先整体校验（路径穿越 / 后缀 / 目标），全部合法才落盘，避免半写入。
    """

    base = get_project_root(root)
    ensure_project_layout(base)
    key, folder = _inbox_dir(target, base)
    rows = [files] if isinstance(files, dict) else list(files or [])
    if not rows:
        raise _error("files 不能为空（需要 [{name, content}]）")
    prepared: list[tuple[str, bytes]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise _error("文件项必须是 {name, content} 对象")
        name = safe_upload_name(row.get("name") or row.get("filename"))
        if name in seen:
            raise _error(f"同一次上传中存在重复文件名：{name}")
        seen.add(name)
        content = row.get("content", row.get("text", ""))
        data = content if isinstance(content, bytes) else str(content or "").encode("utf-8")
        prepared.append((name, data))

    uploaded: list[dict[str, Any]] = []
    for name, data in prepared:
        final_name = name
        renamed_from = ""
        overwritten = False
        if (folder / final_name).exists():
            if overwrite:
                overwritten = True
            else:
                final_name, renamed = _unique_inbox_name(folder, name)
                renamed_from = name if renamed else ""
        _atomic_write_bytes(folder / final_name, data)
        uploaded.append(
            {
                "name": final_name,
                "size": len(data),
                "relative": final_name,
                "renamed_from": renamed_from,
                "overwritten": overwritten,
            }
        )
    revision = bump_revision(base)
    inbox = list_inbox_files(base)
    return {
        "ok": True,
        "target": key,
        "label": INBOX_LABELS[key],
        "folder": str(folder),
        "count": len(uploaded),
        "uploaded": uploaded,
        "saved": [item["name"] for item in uploaded],
        "skipped": [],
        "errors": [],
        "revision": revision,
        "inbox": inbox,
        **{key: inbox[key] for key in ("to_extract", "to_translate")},
    }