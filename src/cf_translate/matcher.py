"""基于 SudachiPy 的 CrashFever 术语切词匹配引擎。

关键约束：

* SplitMode.C 形态学切词，并记录全部合法词边界；
* 片假名原子词边界放行：``ハートパネル`` / ``プロテクトブレイク`` 等即使
  被 Sudachi 切成多个 token，也能按完整词条命中；
* 自造片假名连写无缝拆分：``ボムドロップ`` / ``ダメパネブレイク``
  只有在整个 token 能被词表完整覆盖时才允许内部命中；
* 严防腰斩误伤：``ハイドミラージュ`` 不误中 ``ラー``、``ユニット`` 不误中
  ``ユニ``；
* 只读取 ``data/release/`` 中 ``status=approved`` 的已确认词库。
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from sudachipy import SplitMode, dictionary

from .paths import release_dir


_KATAKANA_RE = re.compile(r"^[\u30a0-\u30ff\u3099\u309a]+$")
_VARIANT_DROP = {"・", "ー", "･", "−", "—"}
_CATEGORY_LABELS = {"character": "角色", "alias": "角色", "term": "术语"}


@lru_cache(maxsize=1)
def _get_tokenizer():
    return dictionary.Dictionary(dict="core").tokenizer()


def _is_combining_mark(char: str) -> bool:
    """是否为需要与前一字符合并的浊点 / 半浊点（含半角形式）。"""
    if char in {"ﾞ", "ﾟ", "\u3099", "\u309a"}:
        return True
    folded = unicodedata.normalize("NFKC", char)
    return bool(folded) and unicodedata.combining(folded[0]) != 0


def _nfkc_stream(text: str) -> tuple[str, list[tuple[int, int]]]:
    """把原文 NFKC 归一化，并记录每个归一化字符对应的原文区间。

    半角片假名两字符（``ﾎ`` + ``ﾟ``）会折成一个（``ポ``），字符数不再一一对应，
    所以必须带着区间映射走，命中后才能还原成原文里的真实切片。
    """
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    index = 0
    length = len(text)
    while index < length:
        end = index + 1
        # 吸收后续浊点 / 半浊点，保证 ﾎ+ﾟ 一起折成 ポ。
        while end < length and _is_combining_mark(text[end]):
            end += 1
        for char in unicodedata.normalize("NFKC", text[index:end]):
            chars.append(char)
            spans.append((index, end))
        index = end
    return "".join(chars), spans


def _normalize_variant(text: str) -> str:
    """归一化词条键：NFKC 折叠半角片假名，再去掉 ・ー 等可省略符号。

    NFKC 会把半角片假名（``ﾎﾟｲｽﾞﾝ``）折成全角（``ポイズン``），
    否则词库里写全角、原文写半角时永远匹配不上。
    """
    folded = unicodedata.normalize("NFKC", text or "")
    return "".join(ch for ch in folded if ch not in _VARIANT_DROP)


def _is_katakana_token(surface: str) -> bool:
    return bool(surface) and bool(_KATAKANA_RE.fullmatch(surface))


@dataclass
class _Entry:
    src: str
    target: str
    kind: str
    category: str
    domain: str = ""
    canonical: str = ""
    character_target: str = ""
    related_character: str = ""
    related: list[str] = field(default_factory=list)
    ambiguous: bool = False
    ambiguous_reason: str = ""
    translation_note: str = ""
    priority: int = 0
    # 归一化键（NFKC + 去 ・ー），用于索引与切分判断。
    norm_src: str = ""
    # 仅 NFKC、保留 ・ー 的形态，用于在归一化文本上定位真实结束位置。
    norm_full: str = ""
    # 归一化后的键长，以及是否允许“省略 ー/・”的宽松匹配。
    # 短词条（如 リー/ムー/トール）归一化后只剩 1~2 个假名，
    # 绝不能把它们当成任意片假名词的一部分去命中，否则
    # リトルフレイム 会被拆成 リ(リー) + トル(トール) + フレイ + ム(ムー)。
    key_len: int = 0
    loose_ok: bool = True


@dataclass
class _Node:
    children: dict[str, "_Node"] = field(default_factory=dict)
    entries: list[_Entry] = field(default_factory=list)


class Matcher:
    """术语匹配器；可传入条目列表，也可从 release 目录加载。"""

    def __init__(
        self,
        characters: Iterable[dict[str, Any]] | None = None,
        terms: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        self.characters = [item for item in characters or [] if isinstance(item, dict)]
        self.terms = [item for item in terms or [] if isinstance(item, dict)]
        self._root = _Node()
        self._max_key_len = 0
        self._keys: set[str] = set()
        self._entries: list[_Entry] = []
        self._build_index()

    @classmethod
    def load(cls, root: str | Path | None = None) -> "Matcher":
        base = release_dir(root)
        characters = _read_release_list(base / "characters.json", "characters")
        terms = _read_release_list(base / "terms.json", "terms")
        return cls(
            characters=[item for item in characters if _is_approved(item)],
            terms=[item for item in terms if _is_approved(item)],
        )

    # -- 索引 -------------------------------------------------------------
    def _add_entry(self, entry: _Entry) -> None:
        if not entry.src:
            return
        key = _normalize_variant(entry.src)
        if not key:
            return
        entry.norm_src = key
        # 保留 ・ー 的 NFKC 形态：扫描流里长音符仍在，定位结束位置要用它。
        entry.norm_full = unicodedata.normalize("NFKC", entry.src)
        entry.key_len = len(key)
        # 只对“去掉 ー/・ 后仍然足够长”的词条开放宽松匹配；
        # 短词条只接受与原文完全一致的整词命中，避免腰斩误伤。
        entry.loose_ok = len(key) >= 3 or not any(ch in _VARIANT_DROP for ch in entry.src)
        node = self._root
        for char in key:
            node = node.children.setdefault(char, _Node())
        node.entries.append(entry)
        if entry.loose_ok:
            self._keys.add(key)
        self._entries.append(entry)
        self._max_key_len = max(self._max_key_len, len(key))

    def _build_index(self) -> None:
        for character in self.characters:
            if not _is_approved(character):
                continue
            canonical = str(character.get("canonical") or "").strip()
            target = str(character.get("target") or canonical).strip()
            if not canonical:
                continue
            ambiguous = bool(character.get("ambiguous"))
            reason = str(character.get("ambiguous_reason") or "").strip()
            self._add_entry(
                _Entry(
                    src=canonical,
                    target=target,
                    kind="character",
                    category="角色",
                    domain="专名",
                    canonical=canonical,
                    character_target=target,
                    ambiguous=ambiguous,
                    ambiguous_reason=reason if ambiguous else "",
                    translation_note=str(character.get("translation_note") or "").strip(),
                    priority=0,
                )
            )
            for alias in character.get("aliases") or []:
                if not isinstance(alias, dict):
                    continue
                alias_src = str(alias.get("src") or "").strip()
                if not alias_src or alias_src == canonical:
                    continue
                self._add_entry(
                    _Entry(
                        src=alias_src,
                        target=str(alias.get("target") or target).strip(),
                        kind="alias",
                        category="角色",
                        domain="专名",
                        canonical=canonical,
                        character_target=target,
                        related_character=canonical,
                        related=[canonical],
                        ambiguous=ambiguous,
                        ambiguous_reason=reason if ambiguous else "",
                        translation_note=str(
                            alias.get("translation_note")
                            or character.get("translation_note")
                            or ""
                        ).strip(),
                        priority=1,
                    )
                )
        for term in self.terms:
            if not _is_approved(term):
                continue
            src = str(term.get("src") or "").strip()
            if not src:
                continue
            domain = str(term.get("domain") or "机制").strip()
            if domain not in {"机制", "专名"}:
                domain = "机制"
            ambiguous = bool(term.get("ambiguous"))
            reason = str(term.get("ambiguous_reason") or "").strip()
            self._add_entry(
                _Entry(
                    src=src,
                    target=str(term.get("target") or "").strip(),
                    kind="term",
                    category=domain,
                    domain=domain,
                    canonical=src,
                    ambiguous=ambiguous,
                    ambiguous_reason=reason if ambiguous else "",
                    translation_note=str(term.get("translation_note") or "").strip(),
                    priority=2,
                )
            )

    # -- 切词 -------------------------------------------------------------
    def _tokenize(self, text: str):
        return list(_get_tokenizer().tokenize(text, SplitMode.C))

    @staticmethod
    def _boundaries(morphs: list[Any], length: int) -> set[int]:
        boundaries = {0, length}
        for morph in morphs:
            boundaries.add(morph.begin())
            boundaries.add(morph.end())
        return boundaries

    def _segmentable(self, token_surface: str) -> bool:
        """动态规划判断 token 能否被已知词完整覆盖。"""
        text = _normalize_variant(token_surface)
        if not text:
            return False
        if text in self._keys:
            return True
        length = len(text)
        reachable = [False] * (length + 1)
        reachable[0] = True
        for end in range(1, length + 1):
            for start in range(end):
                if reachable[start] and text[start:end] in self._keys:
                    reachable[end] = True
                    break
        return reachable[length]

    def _allowed(
        self, start: int, end: int, boundaries: set[int], morphs: list[Any]
    ) -> tuple[bool, str]:
        if start in boundaries and end in boundaries:
            return True, "boundary"
        # 未对齐 Sudachi 边界时，只允许发生在单个连续片假名 token 内的原子词，
        # 且整个 token 必须能被词表完整覆盖（防腰斩）。
        for morph in morphs:
            if morph.begin() <= start and end <= morph.end():
                if _is_katakana_token(morph.surface()):
                    if self._segmentable(morph.surface()):
                        return True, "katakana_seamless"
                    return False, ""
                return False, ""
        return False, ""

    @staticmethod
    def _entry_end(text: str, start: int, pattern: str) -> int | None:
        """按词条原文计算含 ``・`` / ``ー`` 的实际结束位置。"""
        source_pos = start
        pattern_pos = 0
        while pattern_pos < len(pattern):
            pattern_char = pattern[pattern_pos]
            if pattern_char in _VARIANT_DROP:
                if source_pos < len(text) and text[source_pos] in _VARIANT_DROP:
                    source_pos += 1
                pattern_pos += 1
                continue
            while source_pos < len(text) and text[source_pos] in _VARIANT_DROP:
                source_pos += 1
            if source_pos >= len(text) or text[source_pos] != pattern_char:
                return None
            source_pos += 1
            pattern_pos += 1
        return source_pos

    def _scan(self, text: str) -> list[dict[str, Any]]:
        if not text:
            return []
        # 统一在 NFKC 归一化后的文本上切词与扫描，半角片假名因此能与全角词条对齐；
        # spans 负责把归一化坐标映射回原文，返回的 surface 仍是原文切片。
        norm, spans = _nfkc_stream(text)
        if not norm:
            return []
        morphs = self._tokenize(norm)
        boundaries = self._boundaries(morphs, len(norm))
        stream: list[tuple[str, int]] = []
        for index, char in enumerate(norm):
            if char in _VARIANT_DROP:
                continue
            stream.append((char, index))
        stream_index_of_normalized: dict[int, int] = {
            original: stream_pos for stream_pos, (_, original) in enumerate(stream)
        }

        def to_source(norm_start: int, norm_end: int) -> tuple[int, int]:
            """归一化区间 → 原文区间（取首字符起点到末字符终点）。"""
            first = spans[norm_start][0]
            last = spans[norm_end - 1][1]
            return first, last

        raw_matches: list[dict[str, Any]] = []
        for start in range(len(norm)):
            stream_pos = stream_index_of_normalized.get(start)
            if stream_pos is None:
                continue
            node = self._root
            pos = stream_pos
            consumed = 0
            while pos < len(stream) and consumed < self._max_key_len:
                char, _norm_index = stream[pos]
                node = node.children.get(char)
                if node is None:
                    break
                consumed += 1
                pos += 1
                if not node.entries:
                    continue
                for entry in node.entries:
                    norm_end = self._entry_end(norm, start, entry.norm_full)
                    if norm_end is None:
                        continue
                    src_start, src_end = to_source(start, norm_end)
                    surface = text[src_start:src_end]
                    norm_surface = _normalize_variant(norm[start:norm_end])
                    if not entry.loose_ok:
                        # 短词条：只认归一化后完全一致的整词，且必须落在词边界上。
                        if norm_surface != entry.norm_src:
                            continue
                        if start not in boundaries or norm_end not in boundaries:
                            continue
                    allowed, method = self._allowed(
                        start, norm_end, boundaries, morphs
                    )
                    if not allowed:
                        continue
                    raw_matches.append(
                        {
                            "src": entry.src,
                            "surface": surface,
                            "target": entry.target,
                            "kind": entry.kind,
                            "category": entry.category,
                            "domain": entry.domain,
                            "canonical": entry.canonical,
                            "character_target": entry.character_target,
                            "related_character": entry.related_character,
                            "related": list(entry.related),
                            "ambiguous": entry.ambiguous,
                            "ambiguous_reason": entry.ambiguous_reason,
                            "translation_note": entry.translation_note,
                            "start": src_start,
                            "end": src_end,
                            "method": method,
                            "method_label": (
                                "词边界"
                                if method == "boundary"
                                else "片假名无缝拆分"
                            ),
                            "_priority": entry.priority,
                            # 归一化后（含 ー/・）完全一致：区分 ケーター 与 ケータ 这类
                            # 去掉长音后同形的词条，避免本名抢走别称的命中。
                            "_exact_full": norm[start:norm_end] == entry.norm_full,
                            "_exact": norm_surface == entry.norm_src,
                            "_pattern_len": len(entry.src),
                        }
                    )

        # 同一个 span 只保留最合适的一个条目：
        # 完整形态（含 ー/・）一致者优先，其次本名优先于别名/术语。
        grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
        for match in raw_matches:
            grouped[(match["start"], match["end"])].append(match)
        chosen_per_span: list[dict[str, Any]] = []
        for items in grouped.values():
            items.sort(
                key=lambda item: (
                    not item["_exact_full"],
                    not item["_exact"],
                    item["_priority"],
                    -item["_pattern_len"],
                    item["src"],
                )
            )
            chosen_per_span.append(items[0])

        # 全局最长优先 + 不重叠选择；同长度时位置靠前者优先。
        chosen_per_span.sort(
            key=lambda item: (
                -(item["end"] - item["start"]),
                item["start"],
                item["_priority"],
            )
        )
        selected: list[dict[str, Any]] = []
        occupied: list[tuple[int, int]] = []
        for match in chosen_per_span:
            if any(
                not (match["end"] <= left or match["start"] >= right)
                for left, right in occupied
            ):
                continue
            selected.append(match)
            occupied.append((match["start"], match["end"]))
        selected.sort(key=lambda item: item["start"])
        for item in selected:
            for key in ("_priority", "_exact", "_exact_full", "_pattern_len"):
                item.pop(key, None)
        return selected

    # -- 对外 -------------------------------------------------------------
    def match(self, text: str) -> list[dict[str, Any]]:
        return self._scan(text or "")

    def tokens(self, text: str) -> list[dict[str, Any]]:
        """返回 Sudachi 词块及其是否已被命中词条覆盖（供新词预警）。"""
        source = text or ""
        if not source:
            return []
        spans = [(item["start"], item["end"]) for item in self._scan(source)]
        rows: list[dict[str, Any]] = []
        for morph in self._tokenize(source):
            begin, end = morph.begin(), morph.end()
            covered = any(left <= begin and end <= right for left, right in spans)
            rows.append(
                {
                    "surface": morph.surface(),
                    "pos": "-".join(morph.part_of_speech()),
                    "begin": begin,
                    "end": end,
                    "covered": covered,
                }
            )
        return rows

    def valid_boundaries(self, text: str) -> set[int]:
        return self._boundaries(self._tokenize(text), len(text))

    def matched_category_counts(self, text: str) -> dict[str, int]:
        counts = {"角色": 0, "别称": 0, "机制": 0, "专名": 0}
        for match in self.match(text):
            if match["kind"] == "alias":
                counts["别称"] += 1
            elif match["kind"] == "character":
                counts["角色"] += 1
            elif match["category"] == "专名":
                counts["专名"] += 1
            else:
                counts["机制"] += 1
        return counts

    def format_constraints(self, matched: list[dict[str, Any]] | None) -> str:
        return format_constraints(matched or [])


def _read_release_list(path: Path, key: str) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"词库文件损坏：{path}：{exc}") from exc
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _is_approved(item: dict[str, Any]) -> bool:
    return str(item.get("status") or "approved") == "approved"


def format_constraints(matched: list[dict[str, Any]] | None) -> str:
    """把匹配结果格式化为可直接塞入提示词的术语约束。"""
    items = matched or []
    if not items:
        return "【CrashFever 术语约束】\n（本段未命中已发布术语）"

    deduped: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        key = (
            str(item.get("kind", "")),
            str(item.get("canonical") or item.get("src", "")),
            str(item.get("src", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    lines = ["【CrashFever 术语约束】"]
    for index, item in enumerate(deduped, start=1):
        src = str(item.get("src", ""))
        target = str(item.get("target", ""))
        kind = str(item.get("kind", ""))
        category = str(item.get("category") or item.get("domain") or "术语")
        if kind == "character":
            type_label = "角色本名"
        elif kind == "alias":
            type_label = "角色别称"
        else:
            type_label = category or "术语"
        exact = "多义" if item.get("ambiguous") else "精确"
        line = f"{index}. {src} → {target}｜{type_label}｜{exact}"
        if item.get("ambiguous"):
            reason = str(item.get("ambiguous_reason") or "").strip()
            line += "\n   多义词，必须结合语境消歧"
            if reason:
                line += f"：{reason}"
        if kind == "alias":
            canonical = str(item.get("canonical") or "")
            character_target = str(item.get("character_target") or "")
            related = str(item.get("related_character") or canonical)
            # 本名已在 src 中时不重复输出关联角色，绝不出现自指。
            if related and related not in src:
                # 本名没有译名时括号里会与括号外重复，等于没给信息，直接不加括号。
                if character_target and character_target != canonical:
                    line += f"；关联角色：{canonical}（{character_target}）"
                else:
                    line += f"；关联角色：{canonical}"
                line += "（仅用于对齐人物设定/性别/口吻，不改变本词译名）"
        translation_note = str(item.get("translation_note") or "").strip()
        if translation_note:
            line += f"；翻译备注：{translation_note}"
        lines.append(line)
    lines.append("以上译名必须优先使用；多义词按消歧说明处理，禁止逐字直译专名。")
    return "\n".join(lines)