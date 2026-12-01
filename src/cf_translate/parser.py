"""文档解析、保护段与均衡切块。

* JSON：递归收集可翻译字符串，保留 ``json_path`` 以便重建；
* Markdown / TXT：按行解析，超长行按句号类标点再切，保留稳定 unit_id；
* 保护段（URL / HTML / Markdown 图片 / 变量）统一替换成可逆令牌；
* ``extract_clean_chunks`` 为术语提炼提供句级均衡切块。
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable


_JP_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_PROTECT_RE = re.compile(
    r"(?P<mdimage>!\[[^\]]*\]\([^)]+\))"
    r"|(?P<html></?[A-Za-z][^>]*>)"
    r"|(?P<url>(?:https?|ftp)://[^\s<>\"')\]}]+)"
    r"|(?P<placeholder>\{\{[^{}\n]+\}\}|\{[^{}\n]+\}|%\([^)]+\)[sdifr]|%\d+\$[sdifr]|%[sdifr])"
)
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_SKIP_KEYS = {
    "id",
    "uuid",
    "key",
    "asset",
    "asset_id",
    "asset_path",
    "path",
    "url",
    "image",
    "image_path",
    "icon",
    "icon_path",
    "file",
    "filename",
    "file_name",
    "hash",
    "md5",
    "sha1",
    "sha256",
    "version",
    "created_at",
    "updated_at",
    "timestamp",
}
MAX_UNIT_CHARS = 160


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _is_skipped_key(key: str) -> bool:
    lowered = key.lower()
    return lowered in _SKIP_KEYS or lowered.endswith("_id") or lowered.endswith("_path")


def _has_translatable_text(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if _JP_RE.search(stripped):
        return True
    # 纯拉丁短标题也可能需要翻译，但过滤明显的资源标识与 URL。
    if re.fullmatch(r"[\w./:#\-]{1,80}", stripped) and not re.search(r"[A-Za-z]{2,}", stripped):
        return False
    if re.search(r"\.(png|jpg|jpeg|webp|gif|mp3|ogg|wav|json|asset|prefab)$", stripped, re.I):
        return False
    return bool(re.search(r"[A-Za-z]{3,}", stripped)) and " " in stripped


def protect_text(text: str, token_prefix: str = "⟦CFP") -> tuple[str, list[dict[str, str]]]:
    """把 URL / HTML / Markdown 图片 / 变量替换成可逆占位令牌。"""
    mapping: list[dict[str, str]] = []
    pieces: list[str] = []
    last = 0
    for index, match in enumerate(_PROTECT_RE.finditer(text)):
        pieces.append(text[last : match.start()])
        token = f"{token_prefix}:{index}⟧"
        pieces.append(token)
        mapping.append(
            {
                "token": token,
                "value": match.group(0),
                "kind": match.lastgroup or "protected",
            }
        )
        last = match.end()
    pieces.append(text[last:])
    return "".join(pieces), mapping


def restore_protected(text: str, mapping: Iterable[dict[str, Any]] | None) -> str:
    """无损还原 ``protect_text`` 的保护段。"""
    if not text:
        return text
    restored = text
    for item in mapping or []:
        token = str(item.get("token", ""))
        value = str(item.get("value", ""))
        if token:
            restored = restored.replace(token, value)
    return restored


def _renumber(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """unit_id 就是文档内的序号：1、2、3……

    模型只需回填一个数字，比 16 位摘要更难抄错，也省 token。
    任务重建时同一份原文仍会得到同一批序号。
    """
    for index, unit in enumerate(units, start=1):
        unit["unit_id"] = str(index)
    return units


def _walk_json(value: Any, path: list[str | int], output: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if _is_skipped_key(str(key)):
                continue
            _walk_json(child, [*path, str(key)], output)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _walk_json(child, [*path, index], output)
    elif isinstance(value, str) and _has_translatable_text(value):
        identity = json.dumps(path, ensure_ascii=False)
        masked, mapping = protect_text(value)
        output.append(
            {
                "unit_id": "",   # 解析结束后统一编号
                "source": value,
                "text": masked,
                "protection": mapping,
                "json_path": path,
                "kind": "json",
            }
        )


def split_sentences(text: str, max_chars: int = MAX_UNIT_CHARS) -> list[str]:
    """按句号类标点切成短句；单句过长时硬切，保证单元粒度可控。"""
    text = text or ""
    if len(text) <= max_chars:
        return [text] if text.strip() else []
    pieces = [piece for piece in _SENTENCE_RE.findall(text) if piece.strip()]
    result: list[str] = []
    for piece in pieces:
        if len(piece) <= max_chars:
            result.append(piece)
            continue
        for start in range(0, len(piece), max_chars):
            chunk = piece[start : start + max_chars]
            if chunk.strip():
                result.append(chunk)
    return result or ([text] if text.strip() else [])


def parse_text(text: str, kind: str = "txt") -> list[dict[str, Any]]:
    """解析 Markdown / TXT 文本，返回待译单元。"""
    units: list[dict[str, Any]] = []
    in_fence = False
    line_no = 0
    for raw_line in text.splitlines():
        line_no += 1
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not stripped:
            continue
        if kind in {"md", "markdown"}:
            stripped = re.sub(r"^#{1,6}\s*", "", stripped)
            if stripped.startswith(("- ", "* ", "> ")):
                stripped = stripped[2:].strip()
            if not stripped:
                continue
        if not (_JP_RE.search(stripped) or re.search(r"[A-Za-z]{2,}", stripped)):
            continue
        sentences = split_sentences(stripped)
        for sentence_index, sentence in enumerate(sentences):
            identity = f"line:{line_no}:{sentence_index}"
            masked, mapping = protect_text(sentence)
            units.append(
                {
                    "unit_id": "",   # 解析结束后统一编号
                    "source": sentence,
                    "text": masked,
                    "protection": mapping,
                    "json_path": None,
                    "line_no": line_no,
                    "kind": kind,
                }
            )
    return _renumber(units)


def parse_document(path: str | Path) -> list[dict[str, Any]]:
    """解析 JSON / Markdown / 文本，返回待译单元。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        data = json.loads(_read_text(file_path))
        units: list[dict[str, Any]] = []
        _walk_json(data, [], units)
        return _renumber(units)
    if suffix in {".md", ".markdown", ".txt"}:
        return parse_text(_read_text(file_path), suffix.lstrip("."))
    raise ValueError(f"不支持的文档类型：{suffix}")


def _split_balanced(text: str, max_chars: int) -> list[str]:
    """按句号类标点均衡切块，尽量不把一个句子劈成两半。"""
    if len(text) <= max_chars:
        return [text] if text.strip() else []
    parts = re.split(r"(?<=[。！？!?；;])", text)
    chunks: list[str] = []
    current = ""
    for part in parts:
        if len(part) > max_chars:
            if current.strip():
                chunks.append(current)
                current = ""
            for start in range(0, len(part), max_chars):
                piece = part[start : start + max_chars]
                if piece.strip():
                    chunks.append(piece)
            continue
        if current and len(current) + len(part) > max_chars:
            chunks.append(current)
            current = part
        else:
            current += part
    if current.strip():
        chunks.append(current)
    return chunks


def _sentences_for_chunking(text: str, max_chars: int) -> list[str]:
    """只按标点断句，仅对单句超长的做硬切。

    与 ``_split_balanced`` 的区别：后者会把整段提前切成 ``max_chars`` 的片段，
    那样每个片段自身就顶到上限，后续再怎么分配也均不出来。
    """
    parts = [piece for piece in re.split(r"(?<=[。！？!?；;])", text) if piece.strip()]
    result: list[str] = []
    for part in parts:
        if len(part) <= max_chars:
            result.append(part)
            continue
        for start in range(0, len(part), max_chars):
            piece = part[start : start + max_chars]
            if piece.strip():
                result.append(piece)
    return result


def extract_clean_chunks(
    path: str | Path,
    max_chunk_chars: int = 3000,
) -> list[dict[str, Any]]:
    """把文档按句/段**均衡**切块，供术语提炼提示词使用。

    先在**句子粒度**上估算块数，再按 ``总字数 / 块数`` 累积封口。
    不能先把长文本切成 ``max_chunk_chars`` 的片段再分配——那样每个片段
    自身就顶到上限，会退化成「首块几个字 + 其余全部满格」的畸形切分。
    """
    if max_chunk_chars <= 0:
        raise ValueError("max_chunk_chars 必须为正整数")
    units = parse_document(path)
    source_doc = Path(path).name

    sentences: list[tuple[str, str]] = []
    for unit in units:
        source = str(unit.get("source", ""))
        unit_id = str(unit.get("unit_id", ""))
        for piece in _sentences_for_chunking(source, max_chunk_chars):
            sentences.append((piece, unit_id))
    if not sentences:
        return []

    total_chars = sum(len(text) for text, _ in sentences) + max(0, len(sentences) - 1)
    count = max(1, -(-total_chars // max_chunk_chars))   # ceil
    count = min(count, len(sentences))
    ideal = total_chars / count

    chunks: list[dict[str, Any]] = []
    current_text = ""
    current_units: list[str] = []

    def flush() -> None:
        nonlocal current_text, current_units
        text = current_text.strip()
        if text:
            chunks.append(
                {
                    "chunk_id": f"chunk_{len(chunks) + 1:04d}",
                    "text": text,
                    "source_doc": source_doc,
                    "unit_ids": current_units,
                    "char_count": len(text),
                }
            )
        current_text = ""
        current_units = []

    for piece, unit_id in sentences:
        addition = piece if not current_text else "\n" + piece
        if current_text:
            over_limit = len(current_text) + len(addition) > max_chunk_chars
            # 够理想体积、且后面还要留出块数时就封口，避免尾块过小。
            reached_ideal = len(current_text) >= ideal and len(chunks) < count - 1
            if over_limit or reached_ideal:
                flush()
                addition = piece
        current_text += addition
        if unit_id not in current_units:
            current_units.append(unit_id)
    flush()
    return chunks


def rebuild_json(
    original: Any,
    units: Iterable[dict[str, Any]],
    translations: dict[str, str],
) -> Any:
    """依据解析单元中的 ``json_path`` 重建 JSON 对象（不修改 original）。"""
    rebuilt = copy.deepcopy(original)
    for unit in units:
        path = unit.get("json_path")
        if not path:
            continue
        translated = translations.get(str(unit.get("unit_id", "")))
        if translated is None:
            continue
        cursor: Any = rebuilt
        try:
            for key in path[:-1]:
                cursor = cursor[int(key)] if isinstance(cursor, list) else cursor[key]
            last = path[-1]
            if isinstance(cursor, list):
                cursor[int(last)] = translated
            else:
                cursor[last] = translated
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return rebuilt


def rebuild_text(
    original: str,
    units: Iterable[dict[str, Any]],
    translations: dict[str, str],
    kind: str = "txt",
) -> str:
    """按 ``line_no`` 把译文替换回原文，保留原有行序、空行与未翻译行。

    ``parse_text`` 会把一行拆成多句（``split_sentences``），因此同一行可能对应
    多个单元；此时按单元顺序在同一行内替换，拼回一行。

    ``parse_text`` 解析时已剥掉 Markdown 的 ``#``/``- ``/``> `` 前缀（只把正文
    交给模型），所以这里要用**原始行**做前缀模板，而不是用剥离后的句子拼接，
    否则会出现 ``# # 标题``。
    """
    by_line: dict[int, list[tuple[str, str]]] = {}
    for unit in units:
        line_no = unit.get("line_no")
        if not isinstance(line_no, int):
            continue
        translated = translations.get(str(unit.get("unit_id", "")))
        if translated is None:
            continue
        by_line.setdefault(line_no, []).append(
            (str(unit.get("source") or ""), translated)
        )

    out_lines: list[str] = []
    for index, raw_line in enumerate(original.splitlines(), start=1):
        pairs = by_line.get(index)
        if not pairs:
            out_lines.append(raw_line)
            continue
        # 原始行的缩进与 Markdown 前缀原样保留，只替换正文部分。
        body_start = len(raw_line) - len(raw_line.lstrip())
        prefix = raw_line[:body_start]
        body = raw_line[body_start:]
        if kind in {"md", "markdown"}:
            match = re.match(r"^(#{1,6}\s+|[-*]\s+|>\s+)", body)
            if match:
                prefix += match.group(1)
                body = body[len(match.group(1)) :]
        rebuilt = body
        for source, translated in pairs:
            if source and source in rebuilt:
                rebuilt = rebuilt.replace(source, translated, 1)
            elif len(pairs) == 1:
                rebuilt = translated
        out_lines.append(prefix + rebuilt)
    return "\n".join(out_lines)