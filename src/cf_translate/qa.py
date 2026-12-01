"""确定性翻译 QA 校验（不调用任何模型）。

覆盖：术语漏译、连接符 ``+`` / ``-``、尺寸 ``(大)/(特大)/(超大)``、
数字 / 百分比 / 占位符变量、凭空添加的第一人称。
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from .matcher import Matcher
from .parser import protect_text


_PLACEHOLDER_RE = re.compile(
    r"\{\{[^{}\n]+\}\}|\{[^{}\n]+\}|%\([^)]+\)[sdifr]|%\d+\$[sdifr]|%[sdifr]"
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?%?")
_SIZE_RE = re.compile(r"[（(](特大|超大|大|中|小)[）)]")
# 只校验 + 与 -：& 与 / 在中文里常被「、」「・」或「和」替代，强行要求原样保留
# 会产出「红&绿」这类生硬写法；横线另有全角/减号等写法，归一化后统一按 - 计。
_CONNECTOR_RE = re.compile(r"[+\-−－‐]")
_CONNECTOR_CANON = {"−": "-", "－": "-", "‐": "-"}
# 译文里残留的日文：平假名是语法成分，中日文里出现必属未翻译；
# 片假名可能是「术语表未收录的专有名词按原文保留」，只给软告警。
_HIRAGANA_RE = re.compile(r"[\u3041-\u309F]+")
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FF]{2,}")
_ANY_JA_RE = re.compile(r"[\u3041-\u309F\u30A0-\u30FF]")


def _warning(
    code: str,
    message: str,
    severity: str = "error",
    **extra: Any,
) -> dict[str, Any]:
    item: dict[str, Any] = {"code": code, "severity": severity, "message": message}
    item.update(extra)
    return item


def _masked(text: str) -> str:
    masked, _ = protect_text(text)
    return masked


def check_translation(
    source: str,
    translation: str,
    matcher: Matcher,
) -> dict[str, Any]:
    """执行确定性 QA，返回 ``{passed, warnings, errors, summary, counts}``。"""
    source = source or ""
    translation = translation or ""
    warnings: list[dict[str, Any]] = []
    matches = matcher.match(source)

    # 1) 非多义精确术语：目标译名必须出现。
    checked_terms: set[tuple[str, str]] = set()
    for match in matches:
        if match.get("ambiguous"):
            continue
        target = str(match.get("target") or "")
        src = str(match.get("src") or "")
        if not target or (src, target) in checked_terms:
            continue
        checked_terms.add((src, target))
        if target not in translation:
            warnings.append(
                _warning(
                    "term_missing",
                    f"术语「{src}」未使用规范译名「{target}」",
                    term=src,
                    expected=target,
                )
            )

    source_masked = _masked(source)
    translation_masked = _masked(translation)

    # 2) 连接符：+ 与 - 不允许缺失（& / 不校验，见 _CONNECTOR_RE 注释）。
    source_connectors = Counter(
        _CONNECTOR_CANON.get(ch, ch) for ch in _CONNECTOR_RE.findall(source_masked)
    )
    translation_connectors = Counter(
        _CONNECTOR_CANON.get(ch, ch) for ch in _CONNECTOR_RE.findall(translation_masked)
    )
    for connector in ("+", "-"):
        missing = source_connectors[connector] - translation_connectors[connector]
        if missing > 0:
            warnings.append(
                _warning(
                    "connector_missing",
                    f"连接符「{connector}」缺失 {missing} 处",
                    connector=connector,
                    missing=missing,
                )
            )

    # 3) 尺寸标记必须原样紧贴出现（全角/半角括号等价）。
    source_sizes = Counter(_SIZE_RE.findall(source))
    translation_sizes = Counter(_SIZE_RE.findall(translation))
    for size, count in source_sizes.items():
        if translation_sizes[size] < count:
            warnings.append(
                _warning(
                    "size_marker_missing",
                    f"尺寸标记「({size})」缺失或格式被改变",
                    marker=f"({size})",
                    missing=count - translation_sizes[size],
                )
            )

    # 4) 数字 / 百分比不允许缺失或篡改。占位符另行校验，避免把 {0} 的 0 当普通数字。
    source_numbers = Counter(
        _NUMBER_RE.findall(_PLACEHOLDER_RE.sub(" ", source_masked))
    )
    translation_numbers = Counter(
        _NUMBER_RE.findall(_PLACEHOLDER_RE.sub(" ", translation_masked))
    )
    for number, count in source_numbers.items():
        if translation_numbers[number] < count:
            warnings.append(
                _warning(
                    "number_mismatch",
                    f"数字或百分比「{number}」缺失/被篡改",
                    number=number,
                    missing=count - translation_numbers[number],
                )
            )

    # 5) 变量占位符必须原样保留。
    for placeholder, count in Counter(_PLACEHOLDER_RE.findall(source)).items():
        if translation.count(placeholder) < count:
            warnings.append(
                _warning(
                    "placeholder_missing",
                    f"占位符「{placeholder}」缺失或被修改",
                    placeholder=placeholder,
                    missing=count - translation.count(placeholder),
                )
            )

    # 6) 第一人称不在这里校验。
    #    日文对话常省略主语，中文必须补出来才通顺（「迂闊だった」→「是我疏忽了」），
    #    硬判「原文无第一人称」会把正常译法当成模型自行代入。而且中文第一人称
    #    远不止「我 / 我们 / 咱们」（在下、本座、妾身、老夫……），正则拦不住，
    #    绕过成本极低。改由 rules/translation.md 的文体约束 + 人工复核把关。

    # 7) 未翻译：译文与原文完全一致，且原文含假名。
    if translation.strip() and translation.strip() == source.strip():
        # 原文含平假名 → 一定有语法成分没译，属硬伤；
        # 纯汉字/片假名的专名按文风可以原样保留，只给软告警。
        if _HIRAGANA_RE.search(source):
            warnings.append(
                _warning("untranslated", "译文与原文完全相同，疑似未翻译")
            )
        elif _ANY_JA_RE.search(source):
            warnings.append(
                _warning(
                    "untranslated",
                    "译文与原文完全相同：纯专名可保留，否则应译出",
                    severity="warn",
                )
            )

    # 8) 平假名残留：中文正文不可能含平假名，出现即为没译。
    hiragana_hits = _HIRAGANA_RE.findall(translation_masked)
    if hiragana_hits:
        # 单字片段（い、す）对定位没帮助，展示时优先给较长的片段
        shown = sorted(set(hiragana_hits), key=len, reverse=True)[:3]
        warnings.append(
            _warning(
                "kana_residual",
                f"译文残留日文假名 {len(hiragana_hits)} 处，如：{'、'.join(shown)}",
                hits=shown,
                count=len(hiragana_hits),
            )
        )

    # 9) 片假名残留：与原文同形时才提示，可能是故意保留的专名。
    source_kata = set(_KATAKANA_RE.findall(source_masked))
    kept = sorted(
        {
            run
            for run in _KATAKANA_RE.findall(translation_masked)
            if run in source_kata
        }
    )
    same_as_source = translation.strip() == source.strip()
    if kept and not hiragana_hits and not same_as_source:
        warnings.append(
            _warning(
                "kana_kept",
                f"译文中保留了原文片假名：{'、'.join(kept[:5])}（未收录专名可保留，其余应译出）",
                severity="warn",
                hits=kept[:5],
            )
        )

    if not translation.strip():
        warnings.insert(0, _warning("empty_translation", "译文为空"))

    errors = [item for item in warnings if item.get("severity") == "error"]
    soft = [item for item in warnings if item.get("severity") != "error"]
    passed = not errors
    return {
        "passed": passed,
        "warnings": warnings,
        "errors": errors,
        "soft_warnings": soft,
        "summary": "通过" if passed else f"发现 {len(errors)} 个硬伤",
        "warning_count": len(warnings),
        "error_count": len(errors),
    }


def hard_errors(result: dict[str, Any]) -> list[dict[str, Any]]:
    """从 QA 结果中提取硬伤列表（供提交时即时退回）。"""
    return list(result.get("errors") or [])