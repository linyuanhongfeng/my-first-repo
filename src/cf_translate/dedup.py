"""翻译提示词构造时的重复原文折叠（切分与展示保持原样）。

一个场景文件里，说话人标签（``タレス``、``ナレーション``）会重复几十次，
让模型逐条重译纯属浪费。这里**只在构造提示词时**把完全相同的原文折叠成一行，
提交时再按原文相等铺回全部同名单元。

切分、``unit_ids``、网页展示、进度统计都不变——去重只发生在提示词这一层。

**组内重新连续编号**：折叠后如果沿用原始 ``unit_id``，会出现 ``[8]``、``[12]``
这类断号，模型容易误以为漏了内容、或把编号当成「原文被删了」。所以提示词里
改用 ``[1] [2] [3] …`` 的局部连续编号，并由 ``id_map`` 记下它对应的真实单元；
提交时先按 ``id_map`` 还原，再按原文相等铺开。

为什么只认「整串完全相等」：

- ``タレス`` 与 ``タレス教授`` 是不同单元，不合并；
- 同一句原文在不同位置含义不同的情况（如 ``ハート`` 既是心珠又是「心」）
  确实存在，但这类词通常已被术语表标为多义、走消歧指引；而真正高频重复的
  是说话人标签与旁白，含义天然唯一。
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def build_units_text(units: list[dict[str, Any]]) -> tuple[str, dict[int, str]]:
    """渲染「待翻译原文」段，返回 ``(提示词文本, 局部编号→真实 unit_id 映射)``。

    重复原文只出现一次，编号从 1 连续递增，不留断号。模型看到的是
    ``[1]``、``[2]``、``[3]``……这样的连续序列，不会因为原文被折叠而困惑。
    """
    counter = Counter(str(unit.get("source", "")) for unit in units)
    # 只有出现 2 次以上才折叠；单次出现保持原样。
    folded = {src for src, count in counter.items() if count >= 2 and src.strip()}

    id_map: dict[int, str] = {}
    emitted: set[str] = set()
    lines: list[str] = []
    for unit in units:
        source = str(unit.get("source", ""))
        if source in folded:
            if source in emitted:
                continue
            emitted.add(source)
        local_id = len(id_map) + 1
        id_map[local_id] = str(unit.get("unit_id", ""))
        lines.append(f"[{local_id}] {source}")
    return "\n".join(lines), id_map


def restore_ids(
    rows: list[dict[str, Any]],
    id_map: dict[int, str],
) -> list[dict[str, Any]]:
    """把模型返回的局部编号还原成真实 ``unit_id``。

    模型按提示词里的 ``[1] [2] …`` 回答，这里换回真实 id；
    不认识的编号原样保留，由调用方决定如何处理。
    """
    restored: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw_id = str(row.get("unit_id") or "").strip()
        translation = str(row.get("translation") or "").strip()
        try:
            local_id = int(raw_id)
        except (TypeError, ValueError):
            local_id = None
        real_id = id_map.get(local_id, raw_id) if local_id is not None else raw_id
        if real_id:
            restored.append({"unit_id": real_id, "translation": translation})
    return restored


def expand_rows(
    rows: list[dict[str, Any]],
    units: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """按原文相等把模型返回的译文铺到所有同名 ``unit_id``。

    ``rows`` 是 ``[{unit_id, translation}]``（已由 ``restore_ids`` 还原真实 id）。
    每个返回行先确定它对应哪句原文，再把译文写给所有 ``source`` 相同的单元——
    模型只译一次，重复项自动补齐。

    返回顺序按 ``units`` 原始顺序；模型给了独立译文的单元以模型值优先。
    """
    if not rows:
        return rows

    id_to_source = {
        str(unit.get("unit_id", "")): str(unit.get("source", "")) for unit in units
    }
    source_to_ids: dict[str, list[str]] = {}
    for unit in units:
        source_to_ids.setdefault(str(unit.get("source", "")), []).append(
            str(unit.get("unit_id", ""))
        )

    filled: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        unit_id = str(row.get("unit_id") or "").strip()
        translation = str(row.get("translation") or "").strip()
        if not unit_id or not translation:
            continue
        # 模型直接给的单元，以它为准。
        filled[unit_id] = translation
        # 同一原文的其余单元沿用这条译文，除非它们自己也有译文。
        for sibling in source_to_ids.get(id_to_source.get(unit_id, ""), []):
            if sibling != unit_id and not filled.get(sibling):
                filled[sibling] = translation

    order = [str(unit.get("unit_id", "")) for unit in units]
    result = [
        {"unit_id": unit_id, "translation": filled[unit_id]}
        for unit_id in order
        if filled.get(unit_id)
    ]
    # 兜底：模型返回了不在 units 里的 id，不静默丢弃。
    for unit_id, translation in filled.items():
        if unit_id not in order:
            result.append({"unit_id": unit_id, "translation": translation})
    return result
