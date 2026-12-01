"""档案录入时把角色名对齐到原文写法。

模型有时会把 `characters[].name`、`relations` 的方括号实体写成中文译名。
这些字段在翻译阶段要跟术语表和本组原文做匹配，写成译名会对不上，
导致角色被错误裁掉、关系条目丢失。

这里在**档案落盘前**做一次修正：

1. 用术语表建「译名 → 原文名」反查表（characters 的 target→canonical，
   terms 的 target→src，别称同理）；
2. 若某个 `name` 能在反查表里找到原文名，**且该原文名确实出现在本篇原文里**，
   就改回原文名；
3. 找不到依据时保持原样——宁可留着译名，也不臆造一个原文里没有的写法。

第 2 步的「原文里确实出现」是硬条件：反查表可能给出别的场景的写法，
若不校验就替换，会把角色名改成原文根本不存在的形式，比保留译名更糟。
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable

# 关系条目里的方括号实体：[角色名]
_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")

# 与 matcher 保持一致：这些符号在归一化时可省略，全角/半角差异不影响词条身份。
# `・` 全角中点、`･` 半角中点、`ー` 长音符、各种减号/破折号。
_VARIANT_DROP = {"・", "ー", "･", "−", "—"}


def _fold(text: str) -> str:
    """NFKC 折叠全半角，再去掉可省略符号，用于「是否同一词条」的判断。"""
    folded = unicodedata.normalize("NFKC", str(text or ""))
    return "".join(ch for ch in folded if ch not in _VARIANT_DROP)


def _is_combining_mark(char: str) -> bool:
    """半角浊点 / 半浊点：必须与前一个假名一起折叠，否则 ﾊ+ﾟ 折不出 パ。"""
    return char in {"\uff9e", "\uff9f", "\u309b", "\u309c"}


def _fold_with_spans(text: str) -> tuple[str, list[tuple[int, int]]]:
    """整段折叠，并记录每个折叠字符对应的原文区间。

    与 ``matcher._fold_katakana`` 同口径：NFKC 折叠全半角，
    并把 ``ﾊ``+``ﾟ`` 这类浊音组合当作一个整体处理。
    返回的 spans 让「折叠后匹配到」能反推回原文的实际字符区间。
    """
    source = str(text or "")
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(source)
    while index < length:
        end = index + 1
        while end < length and _is_combining_mark(source[end]):
            end += 1
        for char in unicodedata.normalize("NFKC", source[index:end]):
            if char in _VARIANT_DROP:
                continue
            chars.append(char)
            spans.append((index, end))
        index = end
    return "".join(chars), spans


def _find_in_source(original: str, source_text: str) -> str:
    """在原文里找出与 ``original`` 归一化后相等的**实际写法**。

    术语表里写 ``アルセーヌ・ルパン``（全角中点），原文可能是
    ``アルセーヌ･ルパン``（半角中点）甚至 ``ｱﾙｾｰﾇ･ﾙﾊﾟﾝ``（半角片假名）。
    归一化后相同但字面不同，而档案要跟原文比对，因此必须采用原文里的写法，
    否则后续 ``name in group_text`` 依然匹配不上。

    找不到时返回空串。
    """
    target = _fold(original)
    if not target:
        return ""
    folded, spans = _fold_with_spans(source_text)
    position = folded.find(target)
    if position < 0:
        return ""
    start = spans[position][0]
    end = spans[position + len(target) - 1][1]
    return str(source_text)[start:end]


def build_reverse_index(release: dict[str, Any] | None) -> dict[str, str]:
    """从术语表建「译名 → 原文名」反查表。

    只收 `status=approved` 的条目：未审定草稿的译名不稳定，不能用来改档案。
    """
    index: dict[str, str] = {}
    if not isinstance(release, dict):
        return index

    for row in release.get("characters") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "approved") != "approved":
            continue
        original = str(row.get("canonical") or "").strip()
        if not original:
            continue
        target = str(row.get("target") or "").strip()
        if target and target != original:
            index.setdefault(target, original)
        for alias in row.get("aliases") or []:
            if not isinstance(alias, dict):
                continue
            alias_target = str(alias.get("target") or "").strip()
            alias_src = str(alias.get("src") or "").strip()
            if alias_target and alias_src and alias_target != alias_src:
                index.setdefault(alias_target, alias_src)

    for row in release.get("terms") or []:
        if not isinstance(row, dict):
            continue
        if str(row.get("status") or "approved") != "approved":
            continue
        original = str(row.get("src") or "").strip()
        target = str(row.get("target") or "").strip()
        if original and target and target != original:
            index.setdefault(target, original)

    return index


def _pick_original(
    candidate: str,
    reverse: dict[str, str],
    source_text: str,
) -> str:
    """译名 → 原文名，返回原文里的实际写法。

    三步：

    1. 字面完全一致 → 直接用；
    2. 归一化后一致 → 用原文里的实际写法（解决全角 ``・`` / 半角 ``･``）；
    3. 原文里找不到 → 保持原样，不臆造写法。
    """
    original = reverse.get(candidate)
    if not original:
        return candidate
    if original in source_text:
        return original
    found = _find_in_source(original, source_text)
    return found or candidate


def align_profile_names(
    profile: dict[str, Any] | None,
    source_text: str,
    reverse: dict[str, str] | None = None,
) -> dict[str, Any]:
    """把档案里的角色名对齐到原文写法。

    - `characters[].name`：译名能反查出原文名且原文里出现过 → 改回原文名；
    - `relations` 的 `[方括号实体]`：同上；
    - `narrative_focus` 里的译名：同样替换。

    `source_text` 是**本篇完整原文**（不是单个分块），因为档案跨块累积，
    早期分块出现的角色可能在后面才以本名登场。
    """
    if not isinstance(profile, dict):
        return {}
    reverse = reverse or {}
    if not reverse:
        return profile

    text = str(source_text or "")

    # 先定角色名：name 决定后面正文替换要用哪些「译名 → 原文名」映射。
    characters: list[dict[str, Any]] = []
    for row in profile.get("characters") or []:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        name = str(item.get("name") or "").strip()
        if name:
            item["name"] = _pick_original(name, reverse, text)
        characters.append(item)

    # 正文替换表：只处理档案里实际出现的角色。
    # 档案没收录的角色不替换——那等于凭空造角色。
    # 反查表是「译名 → 术语表原文名」，这里要的是「译名 → 原文里的实际写法」，
    # 因此对每个角色名再走一次 _pick_original 拿实际写法。
    translated_of: dict[str, str] = {}
    for row in characters:
        original = str(row.get("name") or "").strip()
        if not original:
            continue
        for translated, table_original in reverse.items():
            if _fold(table_original) == _fold(original):
                translated_of[translated] = original
                break
    # 长名优先，避免「亚森」先命中把「亚森罗宾」拆坏。
    pairs = sorted(translated_of.items(), key=lambda kv: len(kv[0]), reverse=True)

    def swap_text(value: str) -> str:
        """正文里出现的译名换成原文写法。"""
        result = value
        for translated, original in pairs:
            if translated and translated in result:
                result = result.replace(translated, original)
        return result

    def swap_items(values: Any) -> list[str]:
        return [swap_text(str(item)) for item in values or [] if isinstance(item, str)]

    relations: list[str] = []
    for item in profile.get("relations") or []:
        if not isinstance(item, str):
            continue

        def swap(match: re.Match[str]) -> str:
            inner = match.group(1).strip()
            return f"[{_pick_original(inner, reverse, text)}]"

        # 方括号内单独走反查（可能写成译名），正文再统一替换。
        relations.append(swap_text(_BRACKET_RE.sub(swap, item)))

    # identity / note 不处理：它们依附在 characters[] 下，name 已是原文写法，
    # 父字段本身就锚定了实体身份，正文里用什么称谓不影响匹配。
    result = dict(profile)
    result["characters"] = characters
    result["relations"] = relations
    result["narrative_focus"] = swap_text(str(profile.get("narrative_focus") or ""))
    result["narrative_arc"] = swap_items(profile.get("narrative_arc"))
    result["story_theme"] = swap_text(str(profile.get("story_theme") or ""))
    return result


def collect_source_text(units: Iterable[dict[str, Any]] | None) -> str:
    """把整篇单元原文拼成一段文本，供「原文里是否出现过」校验。"""
    parts: list[str] = []
    for unit in units or []:
        if isinstance(unit, dict):
            parts.append(str(unit.get("source") or ""))
    return "\n".join(parts)
