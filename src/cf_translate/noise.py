"""术语提炼噪音门禁（确定性第一道防线）。

三道硬门禁：

1. **前缀称号 + 空格 + 已知 / 同批角色名**：如 ``秀雅の郁香者 ケーター``；
2. **已知 / 同批角色名 + 常规敬称后缀**：如 ``ケーター卿``、``ガレスちゃん``
   （``アーちゃん`` 这类不以完整本名为基底的变形爱称不受影响）；
3. **非角色词挂关联角色**，以及**卡面称号硬截断前缀**：如 ``鎌振の定貌者``。
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from .schema import HONORIFICS


COMMON_WORDS = {
    "コスプレ",
    "コスプレイヤー",
    "ホスト",
    "メイド",
    "ゲスト",
    "キャスト",
    "おもてなし",
    "国連",
    "文豪",
    "オフィス街",
    "アクセス",
    "勲章",
    "指名",
    "チェキ",
    "少女",
    "敵",
    "召喚士",
}
_COLOR_PREFIX_RE = re.compile(r"^(赤|青|黄|緑|紫|白|黒|虹|金|銀)(?:の)?(.+)$")
_TRANSPARENT_SUFFIX_RE = re.compile(r"^(.*?)(UP|DOWN|アップ|ダウン)$", re.IGNORECASE)
_CARD_TITLE_TRUNC_RE = re.compile(r"^.+の.+者$")
_SPACE_SPLIT_RE = re.compile(r"[\s　]+")


def _known_names(
    characters: Iterable[dict[str, Any]],
    extra: Iterable[str] | None = None,
) -> tuple[set[str], list[str]]:
    names: set[str] = set()
    for character in characters:
        canonical = str(character.get("canonical") or "").strip()
        if canonical:
            names.add(canonical)
        for alias in character.get("aliases") or []:
            if isinstance(alias, dict) and alias.get("src"):
                names.add(str(alias["src"]).strip())
    for value in extra or []:
        text = str(value or "").strip()
        if text:
            names.add(text)
    names.discard("")
    return names, sorted(names, key=len, reverse=True)


def _known_term_sources(terms: Iterable[dict[str, Any]]) -> set[str]:
    return {
        str(term.get("src") or "").strip()
        for term in terms
        if str(term.get("src") or "").strip()
    }


def noise_reason(
    candidate: dict[str, Any],
    characters: Iterable[dict[str, Any]],
    terms: Iterable[dict[str, Any]],
    extra_characters: Iterable[str] | None = None,
) -> str:
    """返回命中的噪音原因；空字符串表示保留。"""
    category = str(candidate.get("category") or "机制")
    src = str(candidate.get("src") or "").strip()
    related = [str(item).strip() for item in candidate.get("related") or [] if str(item).strip()]
    if not src:
        return "空词条"
    if src in COMMON_WORDS:
        return "日常通用词"

    known_names, name_list = _known_names(characters, extra_characters)
    known_terms = _known_term_sources(terms)
    all_known = known_names | known_terms

    # 门禁 3a：非角色词禁止挂关联角色。
    if category != "角色" and related:
        return "非角色词不得关联角色"

    if category == "角色":
        # 门禁 1：前缀称号 + 空格 + 已知 / 同批角色名。
        parts = [part for part in _SPACE_SPLIT_RE.split(src) if part]
        if len(parts) >= 2:
            tail = parts[-1]
            if tail in known_names and src != tail:
                return "卡面/换装称号与本名整串"
        # 门禁 2：已知 / 同批角色名 + 常规敬称后缀。
        for name in name_list:
            if src != name and src.startswith(name) and src[len(name) :] in HONORIFICS:
                return "本名+常规敬称"
        if src.endswith(HONORIFICS):
            base = src
            for honorific in sorted(HONORIFICS, key=len, reverse=True):
                if base.endswith(honorific):
                    base = base[: -len(honorific)]
                    break
            if base in known_names:
                return "本名+常规敬称"
        # 门禁 3b：卡面称号硬截断的半截修饰（xxxのyyy者）。
        if _CARD_TITLE_TRUNC_RE.fullmatch(src) and src not in known_names:
            return "卡面称号硬截断的半截修饰"

    # 附加：颜色 / 属性 + 已知词的透明派生短语。
    if src not in all_known:
        color_match = _COLOR_PREFIX_RE.fullmatch(src)
        if color_match and len(color_match.group(2)) >= 2:
            return "颜色/属性+已知词的透明派生短语"
        suffix_match = _TRANSPARENT_SUFFIX_RE.fullmatch(src)
        if suffix_match:
            base = suffix_match.group(1)
            if base in all_known or base.endswith("力"):
                return "数值/属性+已知词的透明派生短语"
    return ""


def filter_candidates(
    items: Iterable[dict[str, Any]],
    characters: Iterable[dict[str, Any]],
    terms: Iterable[dict[str, Any]],
    extra_characters: Iterable[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """返回 ``(保留项, 被剔除项)``，被剔除项带 ``noise_reason``。"""
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    char_list = list(characters)
    term_list = list(terms)
    extras = list(extra_characters or [])
    for item in items:
        reason = noise_reason(item, char_list, term_list, extras)
        if reason:
            rejected.append({**item, "noise_reason": reason})
        else:
            kept.append(item)
    return kept, rejected