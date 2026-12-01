"""数据契约、归一化与校验（纯数据结构，不做磁盘 I/O）。

三类词条：

* ``角色`` —— ``data/release/characters.json`` 的 canonical + aliases；
* ``机制`` / ``专名`` —— ``data/release/terms.json``，``domain`` 只允许这两值。

``ambiguous`` / ``ambiguous_reason`` 与分类正交：非多义词一律清空
``ambiguous_reason``，多义词必须保留消歧说明。
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Iterable


CATEGORIES = ("角色", "机制", "专名")
TERM_DOMAINS = ("机制", "专名")
CANDIDATE_STATUSES = ("pending", "approved", "ignored")
UNIT_STATUSES = ("pending", "warning", "confirmed")
TRANSLATION_NOTE_KEYS = (
    "translation_note",
    "translate_note",
    "trans_note",
    "翻译备注",
    "译注",
    "翻译提示",
    "翻译指引",
)
HONORIFICS = ("様", "さま", "さん", "くん", "君", "ちゃん", "殿", "卿", "氏", "先生", "先輩")
EXPORT_FORMATS = ("txt", "md", "json", "html")


def now_iso() -> str:
    """返回带本地时区的 ISO 8601 时间戳。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return clean_text(value).lower() in {"1", "true", "yes", "y", "是", "有", "多义", "√"}


def as_string_list(value: Any) -> list[str]:
    """把字符串 / 数组统一成去重、去空的字符串数组。"""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        for item in value:
            text = clean_text(item)
            if text and text not in result:
                result.append(text)
        return result
    text = clean_text(value)
    return [text] if text else []


def stable_id(prefix: str, *parts: Any) -> str:
    raw = "\x1f".join(clean_text(part) for part in parts)
    digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return f"{prefix}_{digest}"


def category_of(item: dict[str, Any]) -> str:
    """按 ``category`` / ``domain`` / ``kind`` 推导三大分类之一。"""
    category = clean_text(item.get("category"))
    if category in CATEGORIES:
        return category
    domain = clean_text(item.get("domain"))
    if domain in TERM_DOMAINS:
        return domain
    kind = clean_text(item.get("kind")).lower()
    if kind in {"character", "char", "alias"}:
        return "角色"
    return "机制"


def normalize_contexts(value: Any, limit: int = 10, max_chars: int = 320) -> list[str]:
    """归一化语境数组：精确去重、限条数、限单条长度。

    沿用原 localization-console 的 merge_term_contexts 语义（精确去重），
    上限取 10 条；单条超长时截断，避免词库文件被长段落撑大。
    语境只作人工审核参考，不进翻译提示词。
    """
    items = as_string_list(value)
    result: list[str] = []
    for text in items:
        snippet = text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"
        if snippet and snippet not in result:
            result.append(snippet)
        if len(result) >= max(1, int(limit)):
            break
    return result


def normalize_context_sources(
    value: Any, contexts: Any = None, max_chars: int = 320
) -> dict[str, str]:
    """归一化「语境原句 → 来源文档」映射。

    只保留仍然存在的语境，避免语境被替换后留下无主的来源记录。
    """
    if not isinstance(value, dict):
        return {}
    keep = set(normalize_contexts(contexts)) if contexts is not None else None
    result: dict[str, str] = {}
    for raw_key, raw_value in value.items():
        key = str(raw_key or "").strip()
        label = str(raw_value or "").strip()
        if not key or not label:
            continue
        if len(key) > max_chars:
            key = key[:max_chars].rstrip() + "…"
        if keep is not None and key not in keep:
            continue
        result[key] = label
    return result


def merge_contexts(
    existing: Any, incoming: Any, limit: int = 10, max_chars: int = 320
) -> list[str]:
    """合并两批语境：精确去重、保序、限量（已有在前）。"""
    merged: list[str] = []
    for text in as_string_list(existing) + as_string_list(incoming):
        snippet = text if len(text) <= max_chars else text[:max_chars].rstrip() + "…"
        if snippet and snippet not in merged:
            merged.append(snippet)
        if len(merged) >= max(1, int(limit)):
            break
    return merged


def translation_note_of(item: dict[str, Any] | None) -> str:
    """专属翻译备注：统一给翻译流程看的提示，不进入翻译词库的普通说明字段。"""
    if not isinstance(item, dict):
        return ""
    for key in TRANSLATION_NOTE_KEYS:
        value = item.get(key)
        if value not in (None, ""):
            text = clean_text(value)
            if text:
                return text
    return ""


def normalize_alias(item: dict[str, Any]) -> dict[str, str]:
    return {
        "src": clean_text(item.get("src") or item.get("source")),
        "target": clean_text(item.get("target") or item.get("tgt") or item.get("translation")),
        "translation_note": translation_note_of(item),
    }


def _clean_aliases(
    raw_aliases: Any,
    canonical: str,
    default_target: str,
) -> list[dict[str, str]]:
    aliases: list[dict[str, str]] = []
    if not isinstance(raw_aliases, list):
        return aliases
    for raw in raw_aliases:
        if not isinstance(raw, dict):
            continue
        alias = normalize_alias(raw)
        if not alias["src"] or alias["src"] == canonical:
            continue
        if not alias["target"]:
            alias["target"] = default_target or canonical
        if alias not in aliases:
            aliases.append(alias)
    return aliases


def normalize_ambiguous(item: dict[str, Any]) -> tuple[bool, str]:
    """多义标记与消歧说明正交：非多义词强制清空说明。"""
    reason = clean_text(item.get("ambiguous_reason") or item.get("disambiguation"))
    ambiguous = as_bool(item.get("ambiguous")) or bool(reason)
    return ambiguous, (reason if ambiguous else "")


def _normalize_release_status(item: dict[str, Any]) -> str:
    """词库条目状态：默认 approved；允许 pending/ignored 以「停用」某条。

    翻译流程只注入 approved，因此改成 pending/ignored 即等于暂时不参与翻译，
    但条目仍留在词库里（区别于删除）。
    """
    status = clean_text(item.get("status"))
    if not status:
        return "approved"
    if status not in CANDIDATE_STATUSES:
        raise ValueError(
            f"非法状态「{status}」：只允许 {'、'.join(CANDIDATE_STATUSES)}"
        )
    return status


def normalize_character(item: dict[str, Any]) -> dict[str, Any]:
    canonical = clean_text(
        item.get("canonical") or item.get("src") or item.get("source") or item.get("name")
    )
    target = clean_text(item.get("target") or item.get("tgt") or item.get("translation"))
    ambiguous, reason = normalize_ambiguous(item)
    return {
        "canonical": canonical,
        "target": target or canonical,
        "aliases": _clean_aliases(item.get("aliases"), canonical, target or canonical),
        "ambiguous": ambiguous,
        "ambiguous_reason": reason,
        "translation_note": translation_note_of(item),
        "contexts": normalize_contexts(item.get("contexts")),
        "context_sources": normalize_context_sources(
            item.get("context_sources"), item.get("contexts")
        ),
        "status": _normalize_release_status(item),
    }


def normalize_term(item: dict[str, Any]) -> dict[str, Any]:
    raw_domain = clean_text(item.get("domain") or item.get("category"))
    if raw_domain and raw_domain not in TERM_DOMAINS:
        raise ValueError(
            f"非法领域「{raw_domain}」：只允许 {'、'.join(TERM_DOMAINS)}"
        )
    domain = raw_domain or "机制"
    ambiguous, reason = normalize_ambiguous(item)
    return {
        "src": clean_text(
            item.get("src") or item.get("source") or item.get("canonical")
        ),
        "target": clean_text(
            item.get("target") or item.get("tgt") or item.get("translation")
        ),
        "domain": domain,
        "ambiguous": ambiguous,
        "ambiguous_reason": reason,
        "translation_note": translation_note_of(item),
        "contexts": normalize_contexts(item.get("contexts")),
        "context_sources": normalize_context_sources(
            item.get("context_sources"), item.get("contexts")
        ),
        "status": _normalize_release_status(item),
    }


def _related_of(item: dict[str, Any]) -> list[str]:
    for key in ("related_characters", "related_character", "related", "related_names"):
        if key in item and item.get(key):
            return as_string_list(item.get(key))
    return []


def normalize_candidate(
    item: dict[str, Any],
    doc_name: str = "",
    task_id: str = "",
) -> dict[str, Any]:
    """把提炼结果 / 人工录入统一成 staging 草稿结构。"""
    raw_category = clean_text(item.get("category"))
    kind = clean_text(item.get("kind")).lower()
    if raw_category in CATEGORIES:
        category = raw_category
    elif kind in {"character", "char", "alias"} or item.get("canonical"):
        category = "角色"
    else:
        domain = clean_text(item.get("domain"))
        category = domain if domain in TERM_DOMAINS else "机制"

    src = clean_text(
        item.get("src") or item.get("source") or item.get("canonical") or item.get("name")
    )
    target = clean_text(
        item.get("target") or item.get("tgt") or item.get("translation")
    )
    related = _related_of(item) if category == "角色" else []
    related = [value for value in related if value]

    status = clean_text(item.get("status")) or "pending"
    if status not in CANDIDATE_STATUSES:
        status = "pending"
    created_at = clean_text(item.get("created_at")) or now_iso()
    ambiguous, reason = normalize_ambiguous(item)
    return {
        "id": clean_text(item.get("id")) or stable_id("cand", category, src),
        "category": category,
        "src": src,
        "target": target,
        "related": related,
        "ambiguous": ambiguous,
        "ambiguous_reason": reason,
        "translation_note": translation_note_of(item),
        "contexts": as_string_list(item.get("contexts") or item.get("context")),
        "source_doc": clean_text(item.get("source_doc")) or clean_text(doc_name),
        "task_id": clean_text(item.get("task_id")) or clean_text(task_id),
        "status": status,
        "created_at": created_at,
        "updated_at": clean_text(item.get("updated_at")) or created_at,
    }


def normalize_unit(
    item: dict[str, Any],
    index: int = 0,
    group_index: int = 0,
) -> dict[str, Any]:
    unit_id = clean_text(item.get("unit_id") or item.get("id"))
    source = clean_text(item.get("source") or item.get("text"))
    if not unit_id:
        unit_id = stable_id("u", source, index)
    status = clean_text(item.get("status"))
    if status not in UNIT_STATUSES:
        status = "warning" if (item.get("qa") or {}).get("passed") is False else "pending"
    unit = {
        "unit_id": unit_id,
        "source": source,
        "translation": clean_text(item.get("translation") or item.get("target")),
        "status": status,
        "group_index": int(item.get("group_index", group_index) or 0),
        "matched_terms": item.get("matched_terms") or [],
        "qa": item.get("qa") or {},
        "updated_at": clean_text(item.get("updated_at")) or now_iso(),
    }
    # 重建线索：JSON 的字段路径、文本的行号与文件类型。
    # 导出产物要按原文件结构把译文替换回去，缺了这些就只能输出对照表。
    if item.get("json_path"):
        unit["json_path"] = item["json_path"]
    if isinstance(item.get("line_no"), int):
        unit["line_no"] = item["line_no"]
    if clean_text(item.get("kind")):
        unit["kind"] = clean_text(item.get("kind"))
    if item.get("protection"):
        unit["protection"] = item["protection"]
    return unit


def summarize_units(units: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """统计单元三态与 QA 情况（文档汇总与导出共用）。"""
    unit_list = list(units or [])
    confirmed = pending = warning = 0
    translated = 0
    qa_passed = 0
    qa_warning_count = 0
    for unit in unit_list:
        status = clean_text(unit.get("status"))
        if status == "confirmed":
            confirmed += 1
        elif status == "warning":
            warning += 1
        else:
            pending += 1
        if clean_text(unit.get("translation")):
            translated += 1
        qa = unit.get("qa") or {}
        if qa.get("passed"):
            qa_passed += 1
        qa_warning_count += len(qa.get("warnings") or [])
    total = len(unit_list)
    return {
        "unit_count": total,
        "translated_count": translated,
        "confirmed_count": confirmed,
        "pending_count": pending,
        "warning_count": warning,
        "qa_passed_count": qa_passed,
        "qa_warning_count": qa_warning_count,
        "qa_pass_rate": round((qa_passed / total) * 100, 1) if total else 0.0,
    }


def empty_release() -> dict[str, Any]:
    return {"characters": [], "terms": [], "manifest": empty_manifest()}


def empty_manifest(version: str = "1.0.0") -> dict[str, Any]:
    return {
        "version": version,
        "updated_at": now_iso(),
        "character_count": 0,
        "alias_count": 0,
        "term_count": 0,
        "mechanism_count": 0,
        "proper_noun_count": 0,
        "notes": "",
    }


def empty_staging() -> dict[str, Any]:
    return {"candidates": []}


def empty_translation_document(doc_name: str = "") -> dict[str, Any]:
    total = summarize_units([])
    return {
        "doc_name": doc_name,
        "task_id": "",
        "source_file": "",
        "document_profile": {},
        "groups": [],
        "units": [],
        "updated_at": now_iso(),
        **total,
    }


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------


def validate_character(item: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    canonical = clean_text(item.get("canonical"))
    if not canonical:
        errors.append("canonical 不能为空")
    if not clean_text(item.get("target")):
        errors.append("target 不能为空")
    aliases = item.get("aliases")
    if not isinstance(aliases, list):
        errors.append("aliases 必须是数组")
        aliases = []
    seen: set[str] = set()
    for alias in aliases:
        if not isinstance(alias, dict):
            errors.append("alias 必须是对象")
            continue
        alias_src = clean_text(alias.get("src"))
        if not alias_src:
            errors.append("alias.src 不能为空")
        if alias_src == canonical:
            errors.append("aliases 不得包含 canonical 自指")
        if alias_src in seen:
            errors.append(f"alias 重复：{alias_src}")
        seen.add(alias_src)
    if as_bool(item.get("ambiguous")) and not clean_text(item.get("ambiguous_reason")):
        errors.append("多义角色必须提供 ambiguous_reason")
    if not as_bool(item.get("ambiguous")) and clean_text(item.get("ambiguous_reason")):
        errors.append("非多义角色不得保留 ambiguous_reason")
    return errors


def validate_term(item: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not clean_text(item.get("src")):
        errors.append("src 不能为空")
    if not clean_text(item.get("target")):
        errors.append("target 不能为空")
    if clean_text(item.get("domain")) not in TERM_DOMAINS:
        errors.append("domain 必须为 机制 或 专名")
    if as_bool(item.get("ambiguous")) and not clean_text(item.get("ambiguous_reason")):
        errors.append("多义术语必须提供 ambiguous_reason")
    if not as_bool(item.get("ambiguous")) and clean_text(item.get("ambiguous_reason")):
        errors.append("非多义术语不得保留 ambiguous_reason")
    return errors


def validate_candidate(item: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not clean_text(item.get("id")):
        errors.append("id 不能为空")
    if clean_text(item.get("category")) not in CATEGORIES:
        errors.append("category 必须为 角色/机制/专名")
    if not clean_text(item.get("src")):
        errors.append("src 不能为空")
    if clean_text(item.get("status")) not in CANDIDATE_STATUSES:
        errors.append("status 必须为 pending/approved/ignored")
    if clean_text(item.get("category")) != "角色" and item.get("related"):
        errors.append("非角色词不得挂关联角色")
    if as_bool(item.get("ambiguous")) and not clean_text(item.get("ambiguous_reason")):
        errors.append("多义词条必须提供 ambiguous_reason")
    return errors


def validate_release(
    characters: Iterable[dict[str, Any]],
    terms: Iterable[dict[str, Any]],
) -> list[str]:
    errors: list[str] = []
    seen_characters: set[str] = set()
    seen_aliases: set[str] = set()
    for character in characters:
        errors.extend(validate_character(character))
        canonical = clean_text(character.get("canonical"))
        if canonical in seen_characters:
            errors.append(f"角色重复：{canonical}")
        seen_characters.add(canonical)
        for alias in character.get("aliases") or []:
            alias_src = clean_text(alias.get("src"))
            if alias_src in seen_aliases:
                errors.append(f"别称跨角色重复：{alias_src}")
            seen_aliases.add(alias_src)
    seen_terms: set[str] = set()
    for term in terms:
        errors.extend(validate_term(term))
        src = clean_text(term.get("src"))
        if src in seen_terms:
            errors.append(f"术语重复：{src}")
        seen_terms.add(src)
    return errors


def normalize_search_text(value: str) -> str:
    return re.sub(r"\s+", "", clean_text(value)).casefold()