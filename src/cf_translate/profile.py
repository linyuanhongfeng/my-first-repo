"""剧情档案的契约与增量合并。

移植自原项目 ``localization-console`` 的 ``document_profiler``：档案不是「一角色三字段」，
而是「一角色多条事实」。字段结构决定合并质量——

* ``identity`` / ``note`` 是**字符串数组**，每条形如「曾任档案库管理员 ➔ 现受评议会派遣…」；
* ``relations`` 是**自然语言字符串数组**，用 ``[角色名]`` 标注实体；
* ``narrative_arc`` 是**时间线数组**，按块去重追加，而 ``narrative_focus`` 只保留最新。

合并按条目做四级判定（完全相同 / 简写跳过 / 超集升级 / 追加），而不是整字段覆盖。
单值字段装不下多块累积的信息，覆盖会丢掉首块最准确的描述。
"""

from __future__ import annotations

import difflib
import re
from typing import Any

# 指纹清洗：去掉一切中英标点、括号、引号与空白，统一小写。
_PUNCT_RE = re.compile(r"[\s\[\]【】\(\)（）「」『』:：，,、。；;•\-_*\"'“”`]")
_SENTENCE_RE = re.compile(r"[\s:：，,、。；;•\-_*\"'“”`]")
_ANCHOR_RE = re.compile(r"[\[【]([^\[\]【】]+)[\]】]")
_KEY_STRIP_RE = re.compile(r"[\[\]\(\)（）「」『』【】\"'“”\s]")

# 语义近似阈值：容忍标点与助词的微调，但不把「不同事实」判成重复。
SIMILAR_THRESHOLD = 0.82

# 档案契约版本。结构变更时递增，旧缓存据此失效，避免拿旧结构当有效档案。
PROFILE_VERSION = 2


def empty_profile() -> dict[str, Any]:
    return {
        "story_theme": "",
        "narrative_focus": "",
        "narrative_arc": [],
        "characters": [],
        "relations": [],
    }


def fingerprint(text: Any) -> str:
    """纯汉字/假名/字母指纹，忽略标点与空白差异。"""
    return _PUNCT_RE.sub("", str(text or "")).lower()


def normalize_sentence(text: Any) -> str:
    """时间线去重用的句子指纹：只剔标点空白，绝不截断或做子串折叠。"""
    return _SENTENCE_RE.sub("", str(text or ""))


def is_valid_item(item: Any, is_relation: bool = False) -> bool:
    """内容缺失的条目直接丢弃，避免「[某人]:」这类只有人名没有事实的空壳污染档案。"""
    if not isinstance(item, str):
        return False
    clean = item.strip().strip("\"'“”`")
    if not clean:
        return False
    if len(fingerprint(clean)) < 2:
        return False
    if not is_relation:
        return True
    if ":" in clean or "：" in clean:
        parts = re.split(r"[:：]", clean, maxsplit=1)
        desc = parts[1].strip() if len(parts) > 1 else ""
        return len(fingerprint(desc)) >= 2
    outside = re.sub(r"对?\s*[\[【][^\[\]【】]+[\]】]", "", clean).strip()
    return len(fingerprint(outside)) >= 2


def normalize_items(value: Any, is_relation: bool = False) -> list[str]:
    """把 list / dict / 被字符串化的数组 / 分号分隔的串，统一成清洗后的条目列表。"""
    if not value:
        return []
    items: list[str] = []

    def add(candidate: Any) -> None:
        if candidate is None:
            return
        text = str(candidate).strip().strip("\"'“”`")
        if text and is_valid_item(text, is_relation=is_relation) and text not in items:
            items.append(text)

    if isinstance(value, (list, tuple, set)):
        for entry in value:
            if not entry:
                continue
            if isinstance(entry, dict):
                # 契约只有字符串数组一种写法。对象形状（{from,to,relation} 等）
                # 不再猜测映射，直接视为无效条目丢弃。
                continue
            if isinstance(entry, (list, tuple)):
                for sub in normalize_items(entry, is_relation=is_relation):
                    add(sub)
            elif isinstance(entry, str):
                for sub in re.split(r"[；;\n]\s*", entry):
                    add(sub)
            else:
                add(str(entry))
        return items

    if isinstance(value, dict):
        # 同上：对象形状不映射。
        return items

    for sub in re.split(r"[；;\n]\s*", str(value)):
        add(sub)
    return items


def is_similar(a: Any, b: Any, threshold: float = SIMILAR_THRESHOLD) -> bool:
    """两条描述是否近似复读。"""
    fp_a = fingerprint(a)
    fp_b = fingerprint(b)
    if not fp_a or not fp_b:
        return False
    if fp_a == fp_b or fp_a in fp_b or fp_b in fp_a:
        return True
    return difflib.SequenceMatcher(None, fp_a, fp_b).ratio() >= threshold


def relation_anchors(item: str) -> list[str]:
    """关系条目里被 ``[角色]``／``【角色】`` 标注的目标角色。"""
    targets: list[str] = []
    for match in _ANCHOR_RE.finditer(str(item or "")):
        name = re.sub(r"[\s\"'“”]", "", match.group(1)).strip().lower()
        if name and name not in targets:
            targets.append(name)
    return targets


def _merge_item_list(
    existing: list[str], incoming: list[str], is_relation: bool = False
) -> list[str]:
    """条目级合并：完全相同跳过、简写跳过、超集就地升级、全新追加。"""
    merged = list(existing)
    for item in incoming:
        text = str(item).strip()
        if not text or not is_valid_item(text, is_relation=is_relation):
            continue
        new_fp = fingerprint(text)

        if not is_relation:
            matched = -1
            redundant = False
            for index, old in enumerate(merged):
                old_fp = fingerprint(old)
                if new_fp == old_fp:
                    redundant = True
                    break
                if len(old_fp) >= len(new_fp) and (
                    new_fp in old_fp or is_similar(text, old)
                ):
                    redundant = True
                    break
                if len(new_fp) > len(old_fp) and old_fp in new_fp:
                    matched = index
                    break
            if redundant:
                continue
            if matched >= 0:
                merged[matched] = text
                continue
            if text not in merged:
                merged.append(text)
            continue

        # 关系：以目标角色锚点集合判定聚合与折叠
        new_anchors = relation_anchors(text)
        new_desc = re.sub(r"^.*?[:：]\s*", "", text).strip()
        new_desc_fp = fingerprint(new_desc)
        if new_anchors:
            covered = False
            matched = -1
            for index, old in enumerate(merged):
                old_anchors = relation_anchors(old)
                old_desc = re.sub(r"^.*?[:：]\s*", "", old).strip()
                old_desc_fp = fingerprint(old_desc)

                if set(new_anchors) == set(old_anchors):
                    if new_desc_fp == old_desc_fp:
                        covered = True
                        break
                    if (
                        new_desc_fp in old_desc_fp
                        and len(old_desc_fp) >= len(new_desc_fp)
                    ) or (
                        is_similar(new_desc, old_desc) and len(old) >= len(text)
                    ):
                        covered = True
                        break
                    matched = index
                    break

                if new_desc_fp and old_desc_fp and (
                    new_desc_fp in old_desc_fp or old_desc_fp in new_desc_fp
                ):
                    if set(new_anchors).issubset(set(old_anchors)):
                        covered = True
                        break
                    if set(old_anchors).issubset(set(new_anchors)):
                        matched = index
                        break
            if covered:
                continue
            if matched >= 0:
                merged[matched] = text
                continue

        if text not in merged:
            merged.append(text)

    return merged


def _merge_theme(existing: str, incoming: str) -> str:
    """宏观基调：包含关系优先，真正的新层次才带「【宏观背景演进】」追加。"""
    base = str(existing or "").strip()
    delta = str(incoming or "").strip()
    if not base:
        return delta
    if not delta:
        return base
    if delta == base or delta in base:
        return base
    if base in delta:
        return delta
    return f"{base}\n\n【宏观背景演进】\n{delta}"


def _merge_arc(existing: list[Any], incoming: list[Any], focus: str) -> list[str]:
    """时间线：按句去重追加，不做截断。"""
    base = [str(item).strip() for item in (existing or []) if str(item).strip()]
    addition = [str(item).strip() for item in (incoming or []) if str(item).strip()]
    if not base and focus:
        base = [focus]
    arc: list[str] = []
    seen: set[str] = set()
    for item in base + addition:
        key = normalize_sentence(item)
        if key and key not in seen:
            seen.add(key)
            arc.append(item)
    return arc


def merge_profiles(base: dict[str, Any] | None, delta: dict[str, Any] | None) -> dict[str, Any]:
    """增量合并两份档案，按角色 name 归一化去重，关系按目标锚点聚合。"""
    base = base or {}
    delta = delta or {}
    if not base:
        return _normalize_profile(delta)
    if not delta:
        return _normalize_profile(base)

    theme = _merge_theme(
        base.get("story_theme") or "", delta.get("story_theme") or ""
    )
    base_focus = str(base.get("narrative_focus") or "").strip()
    delta_focus = str(delta.get("narrative_focus") or "").strip()
    focus = delta_focus or base_focus
    # 时间线要收下「本次焦点」：模型只逐块输出 focus，arc 是程序侧累积的。
    addition = list(delta.get("narrative_arc") or [])
    if focus and focus not in [str(item) for item in addition]:
        addition.append(focus)
    arc = _merge_arc(base.get("narrative_arc") or [], addition, focus)

    characters: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def add_character(row: Any) -> None:
        if not isinstance(row, dict):
            return
        name = str(row.get("name") or "").strip()
        identity = normalize_items(row.get("identity"))
        relationships = normalize_items(row.get("relations"), is_relation=True)
        note = normalize_items(row.get("note"))
        if not name and not identity:
            return
        key = _KEY_STRIP_RE.sub("", name).lower() if name else fingerprint(identity[0])
        if not key:
            key = (name or identity[0]).lower()
        if key not in characters:
            order.append(key)
            characters[key] = {
                "name": name or identity[0],
                "identity": identity,
                "relations": relationships,
                "note": note,
            }
            return
        existing = characters[key]
        if identity:
            existing["identity"] = _merge_item_list(
                existing.get("identity") or [], identity
            )
        if relationships:
            existing["relations"] = _merge_item_list(
                existing.get("relations") or [], relationships, is_relation=True
            )
        if note:
            existing["note"] = _merge_item_list(existing.get("note") or [], note)

    for row in list(base.get("characters") or []) + list(delta.get("characters") or []):
        add_character(row)

    relations = _merge_item_list(
        normalize_items(base.get("relations"), is_relation=True),
        normalize_items(delta.get("relations"), is_relation=True),
        is_relation=True,
    )

    return {
        "story_theme": theme,
        "narrative_focus": focus,
        "narrative_arc": arc,
        "characters": [characters[key] for key in order],
        "relations": relations,
    }


def _normalize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """把输入规范成当前契约。"""
    return merge_profiles(empty_profile(), profile)


def format_known_profile(profile: dict[str, Any] | None) -> str:
    """压成「前情已知设定」段，供后续分块接着写。只做展示，不参与合并。"""
    if not isinstance(profile, dict):
        return ""
    theme = str(profile.get("story_theme") or "").strip()
    focus = str(profile.get("narrative_focus") or "").strip()
    arc = [str(item).strip() for item in (profile.get("narrative_arc") or []) if str(item).strip()]
    characters = [row for row in (profile.get("characters") or []) if isinstance(row, dict)]
    relations = [str(item).strip() for item in (profile.get("relations") or []) if str(item).strip()]
    if not any((theme, focus, arc, characters, relations)):
        return ""

    lines = ["【前情已知设定】"]
    if theme:
        lines.append(f"- 故事基调：{theme}")
    if focus:
        lines.append(f"- 已推进到的剧情：{focus}")
    if len(arc) > 1:
        lines.append("- 剧情演进：" + " ➔ ".join(arc[-4:]))
    if characters:
        lines.append("- 已登场角色：")
        for row in characters:
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            bits = [
                *[str(item).strip() for item in (row.get("identity") or []) if str(item).strip()],
                *[str(item).strip() for item in (row.get("note") or []) if str(item).strip()],
            ]
            lines.append(f"  * {name}" + (f"（{'；'.join(bits)}）" if bits else ""))
    if relations:
        lines.append("- 已明确的人物关系：")
        for item in relations:
            lines.append(f"  * {item}")
    else:
        lines.append("- 已明确的人物关系：暂无")
    return "\n".join(lines)


def profile_for_group(
    profile: dict[str, Any] | None,
    group_text: str,
    character_names: set[str] | None = None,
) -> dict[str, Any]:
    """裁剪出「本组用得上」的档案，供翻译提示词注入。

    全量档案有两个害处：一是几千字的角色清单会稀释注意力，二是
    ``narrative_arc`` 记的是后续剧情，提前注入等于剧透，会让本组译文带上未来的口吻。

    因此：
    * ``story_theme`` 保留——全篇基调，短且稳定，帮助把握语气；
    * ``narrative_focus`` 保留——本组所处的剧情进展；
    * ``narrative_arc`` 不注入——那是全篇时间线，与本组无关；
    * ``characters`` / ``relations`` 只留本组原文里真正出现的角色。

    角色命中走两条路：``name`` 直接出现在本组原文里，或来自
    ``character_names``（术语表命中项的 ``src``，即日文原名）。
    """
    if not isinstance(profile, dict):
        return {}
    characters = [row for row in (profile.get("characters") or []) if isinstance(row, dict)]
    relations = [item for item in (profile.get("relations") or []) if isinstance(item, str)]

    text = str(group_text or "")
    names = {
        str(row.get("name") or "")
        for row in characters
        if str(row.get("name") or "") and str(row.get("name")) in text
    }
    names |= {name for name in (character_names or set()) if name}
    names.discard("")

    trimmed = {
        "story_theme": str(profile.get("story_theme") or ""),
        "narrative_focus": str(profile.get("narrative_focus") or ""),
        "characters": [row for row in characters if str(row.get("name") or "") in names],
        "relations": [
            item for item in relations if any(name in item for name in names)
        ],
    }
    return trimmed
