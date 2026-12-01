"""按需语境匹配：从本地原稿里为已入库词条补抓真实原句。

与提炼阶段的自动抓取不同，这里是**人工触发的补充手段**：

* 词条已经存在（在 ``data/release/`` 里），只是语境为空或需要刷新；
* 扫描范围是本机 ``input/`` 下的原稿，不依赖任何任务状态；
* 只读原稿、只写词条语境，不改译名、不改状态。

匹配用 NFKC 归一化比对，所以词库写全角、原稿写半角也能命中。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Iterable

from .extractor import CONTEXT_SENTENCE_RE, extract_contexts_for_source
from .paths import get_project_root, input_extract_dir, input_translate_dir
from .parser import parse_document
from .schema import merge_contexts, normalize_contexts

# 单次按需匹配最多处理多少条词条（0 表示不限）。
MAX_TERMS_PER_RUN = 2000
# 每条词条最多补到多少条语境（与词库容量一致）。
MAX_CONTEXTS_PER_TERM = 10
# 单次扫描最多读多少个原稿文件（0 表示不限，默认全量）。
# 原稿解析结果按文件指纹缓存，所以首次全量较慢，之后接近瞬时。
MAX_SOURCE_FILES = 0


def _iter_sources(root: Path) -> Iterable[Path]:
    """按固定顺序遍历两份收件箱里的原稿。"""
    count = 0
    for folder in (input_translate_dir(root), input_extract_dir(root)):
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in {".json", ".md", ".txt"}:
                continue
            yield path
            count += 1
            if MAX_SOURCE_FILES and count >= MAX_SOURCE_FILES:
                return


# 原稿解析缓存：路径 → (指纹, 纯文本)。全量上万文件时，解析是主要耗时，
# 文件不变就不重复解析。
_SOURCE_TEXT_CACHE: dict[str, tuple[tuple, str]] = {}
_SOURCE_TEXT_CACHE_LIMIT = 20000


def _source_text(path: Path) -> str:
    """把原稿还原成纯文本：JSON 取可翻译字段，其余按原文。

    结果按「修改时间 + 大小」缓存，原稿不变时直接复用，避免每次全量重解析。
    """
    try:
        stat = path.stat()
    except OSError:
        return ""
    key = str(path)
    fingerprint = (stat.st_mtime_ns, stat.st_size)
    hit = _SOURCE_TEXT_CACHE.get(key)
    if hit is not None and hit[0] == fingerprint:
        return hit[1]
    try:
        units = parse_document(path)
    except Exception:
        return ""
    text = "\n".join(
        str(unit.get("source") or unit.get("src") or "") for unit in units
    )
    if len(_SOURCE_TEXT_CACHE) >= _SOURCE_TEXT_CACHE_LIMIT:
        _SOURCE_TEXT_CACHE.clear()
    _SOURCE_TEXT_CACHE[key] = (fingerprint, text)
    return text


def _source_label(path: Path, root: Path) -> str:
    """来源标签：相对 input/ 的路径，取最后两级便于阅读。"""
    try:
        rel = path.relative_to(root / "input").as_posix()
    except ValueError:
        rel = path.name
    parts = rel.split("/")
    return "/".join(parts[-2:]) if len(parts) > 2 else rel


def clear_source_text_cache() -> None:
    """清空原稿解析缓存（原稿批量更新后调用）。"""
    _SOURCE_TEXT_CACHE.clear()


def _build_scan_index(terms: Iterable[str]) -> dict[str, list[str]]:
    """按首字符给词条分桶，供逐字符扫描。

    不用一条大正则：词条上千时，正则要在每个字符位置尝试上千个分支，
    22 万字符的文件单次扫描要 1.2 秒。改成「按首字符查桶 + startswith」
    后，每个位置只需试该字符开头的几个词条（实测快 10 倍）。

    桶内按长度倒序，保证同一起点先试长词；同一起点的多个词条都会被
    返回，所以「ヒューマンユニット」与「ユニ」这类嵌套词不会互相吞掉。
    """
    index: dict[str, list[str]] = {}
    for term in {t for t in terms if t}:
        index.setdefault(term[0], []).append(term)
    for bucket in index.values():
        bucket.sort(key=len, reverse=True)
    return index


def _terms_at(text: str, index: int, terms: list[str]) -> list[str]:
    """列出在 ``index`` 位置起始的全部词条（长词在前）。"""
    return [term for term in terms if text.startswith(term, index)]


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """按句切分，返回每句的 (起, 止) 区间。每个文件只切一次。"""
    return [(m.start(), m.end()) for m in CONTEXT_SENTENCE_RE.finditer(text)]


def _span_of(spans: list[tuple[int, int]], index: int) -> tuple[int, int]:
    """二分定位包含 ``index`` 的句子区间。"""
    low, high = 0, len(spans) - 1
    while low <= high:
        mid = (low + high) // 2
        start, end = spans[mid]
        if index < start:
            high = mid - 1
        elif index >= end:
            low = mid + 1
        else:
            return start, end
    return index, index


def _scan_terms(
    index: dict[str, list[str]],
    text: str,
    buckets: dict[str, list[str]],
    limit: int,
) -> list[tuple[str, str]]:
    """一次扫完文本，返回 (词条, 原句) 列表。

    逐字符查首字符桶，桶内按长度倒序尝试 startswith。同一起点的多个词条
    都会返回，嵌套词不会互相吞掉。
    """
    spans = _sentence_spans(text)
    if not spans:
        return []
    # 同一句里可能命中多个词条，句子只切一次，按 (词条, 句号) 去重。
    sentence_cache: dict[int, str] = {}
    seen: set[tuple[str, int]] = set()
    hits: list[tuple[str, str]] = []
    for pos, char in enumerate(text):
        candidates = index.get(char)
        if not candidates:
            continue
        for term in _terms_at(text, pos, candidates):
            start, end = _span_of(spans, pos)
            if end <= start or (term, start) in seen:
                continue
            seen.add((term, start))
            sentence = sentence_cache.get(start)
            if sentence is None:
                sentence = text[start:end].strip()
                if sentence and len(sentence) > 400:
                    # 与 extract_contexts_for_source 一致：以命中点为中心截 320 字。
                    offset = pos - start
                    cut = max(0, offset - 120)
                    sentence = sentence[cut : cut + 320].strip()
                sentence_cache[start] = sentence
            if sentence:
                hits.append((term, sentence))
    return hits


def match_contexts_for_terms(
    terms: list[dict[str, Any]],
    root: str | Path | None = None,
    refresh: bool = False,
    max_contexts: int = MAX_CONTEXTS_PER_TERM,
    progress: "Callable[[int, int, int], None] | None" = None,
) -> dict[str, Any]:
    """为给定词条从原稿中补抓语境。

    * ``refresh=False``（默认）：只在语境不足 ``max_contexts`` 时补抓，
      已经满额的条目直接跳过，不再扫描原稿。
    * ``refresh=True``：丢弃已有语境，按精确形态重新抓取。
    * 匹配始终按原文**精确形态**，半角不匹配全角。
    """
    base = get_project_root(root)
    targets = [item for item in terms if isinstance(item, dict)]
    if not targets:
        return {"ok": True, "items": [], "matched_terms": 0, "total_contexts": 0}

    limit = max(1, int(max_contexts))
    # 词条原文 → 累积中的语境列表；已满额且不刷新时不进桶，省掉后续扫描。
    buckets: dict[str, list[str]] = {}
    for item in targets:
        src = str(item.get("src") or "").strip()
        if not src:
            continue
        existing = [] if refresh else normalize_contexts(item.get("contexts"), limit=limit)
        if not refresh and len(existing) >= limit:
            continue
        buckets[src] = list(existing)

    if not buckets:
        return {
            "ok": True,
            "items": [],
            "matched_terms": 0,
            "total_contexts": 0,
            "scanned_files": 0,
            "skipped_full": len(targets),
            "refresh": bool(refresh),
        }

    scanned_files = 0
    # 语境原句 → 来源文档（相对 input/ 的路径），供人工回溯。
    sources: dict[str, dict[str, str]] = {src: {} for src in buckets}
    # 按首字符分桶后逐字符扫描：逐词调 extract_contexts_for_source 会把
    # 同一段文本切句上千遍（1.2 万文件 × 2 千词条），实测慢 50 倍以上。
    scan_index = _build_scan_index(buckets)
    sources_list = list(_iter_sources(base))
    total_files = len(sources_list)
    for path in sources_list:
        if all(len(bucket) >= limit for bucket in buckets.values()):
            break
        text = _source_text(path)
        if not text:
            continue
        scanned_files += 1
        # 每 50 个文件回报一次，避免回调本身成为开销。
        if progress is not None and scanned_files % 50 == 0:
            progress(scanned_files, total_files, len(buckets))
        label = _source_label(path, base)
        if not scan_index:
            # 没有可用词条（全为空），无需扫描。
            for src, bucket in buckets.items():
                if len(bucket) >= limit:
                    continue
                found = extract_contexts_for_source(src, text, max_items=limit, exact=True)
                if found:
                    merged = merge_contexts(bucket, found, limit=limit)
                    for sentence in merged:
                        if sentence not in bucket and sentence not in sources[src]:
                            sources[src][sentence] = label
                    bucket[:] = merged
            continue
        for src, sentence in _scan_terms(scan_index, text, buckets, limit):
            bucket = buckets[src]
            if len(bucket) >= limit:
                continue
            merged = merge_contexts(bucket, [sentence], limit=limit)
            for kept in merged:
                if kept not in bucket and kept not in sources[src]:
                    sources[src][kept] = label
            bucket[:] = merged

    items: list[dict[str, Any]] = []
    total_contexts = 0
    for item in targets:
        src = str(item.get("src") or "").strip()
        bucket = buckets.get(src)
        if not bucket:
            continue
        total_contexts += len(bucket)
        items.append(
            {
                "src": src,
                "contexts": bucket,
                # 语境 → 来源文档，前端在每条原句下标注出处。
                "context_sources": sources.get(src) or {},
                "row_id": str(item.get("row_id") or ""),
                "category": str(item.get("category") or ""),
            }
        )

    return {
        "ok": True,
        "items": items,
        "matched_terms": len(items),
        "total_contexts": total_contexts,
        "scanned_files": scanned_files,
        "skipped_full": len(targets) - len(buckets),
        "refresh": bool(refresh),
    }
