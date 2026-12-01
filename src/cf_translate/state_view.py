"""管理台只读状态投影：数据修订哈希与 ``/api/state`` 响应体。

``compute_data_revision`` 只对真正参与业务的数据文件做内容哈希，用来给前端
一个「有没有变」的廉价信号；``build_workspace_data`` 把词库、草稿、翻译产物
打包成旧版管理台仍会读取的整体状态结构。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .paths import get_project_root
from .schema import now_iso
from .store import data_counts, list_translations, load_release, load_staging, release_summary


_DATA_PATTERNS = (
    "data/release/*.json",
    "data/staging/*.json",
    "data/staging/batches/*.json",
    "data/tasks/*.json",
    # 工作区稿件按源目录分层，必须递归统计，否则改稿不会触发修订号变化
    "data/runtime/translations/**/*.json",
    "output/translations/**/*.json",
    "rules/*.txt",
    "rules/*.md",
)


def _file_fingerprint(path: Path, root: Path) -> str:
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        digest = "missing"
    return f"{path.relative_to(root).as_posix()}:{path.stat().st_size if path.exists() else 0}:{digest}"


def compute_data_revision(root: str | Path | None = None) -> str:
    """数据修订哈希：任何数据文件内容变化都会得到新值。"""

    base = get_project_root(root)
    entries: list[str] = []
    for pattern in _DATA_PATTERNS:
        for path in sorted(base.glob(pattern)):
            if path.is_file():
                entries.append(_file_fingerprint(path, base))
    payload = "\n".join(entries).encode("utf-8")
    return f"rev-{hashlib.sha256(payload).hexdigest()[:16]}"


def build_workspace_data(root: str | Path | None = None) -> dict[str, Any]:
    """整体状态：草稿、翻译词库、翻译产物、计数与数据修订。"""

    base = get_project_root(root)
    return {
        "ok": True,
        "generated_at": now_iso(),
        "data_revision": compute_data_revision(base),
        "staging": load_staging(base),
        "release": load_release(base),
        "translations": list_translations(base),
        "release_summary": release_summary(base),
        "counts": data_counts(base),
    }