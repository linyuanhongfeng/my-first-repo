"""极简 revision 计数器：任何数据写入都递增，供网页轮询增量刷新。"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from .paths import ensure_project_layout, get_project_root, revision_path


def _read_int(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    match = re.search(r"\d+", text)
    return int(match.group(0)) if match else 0


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def current_revision(root: str | Path | None = None) -> int:
    return _read_int(revision_path(root))


def bump_revision(root: str | Path | None = None) -> int:
    """递增全局 revision 并返回新值。"""
    base = get_project_root(root)
    ensure_project_layout(base)
    path = revision_path(base)
    value = _read_int(path) + 1
    _atomic_write(path, f"{value}\n")
    return value


def data_revision(root: str | Path | None = None) -> str:
    return f"rev-{current_revision(root)}"