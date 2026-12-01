"""文风总纲读取：整篇注入，不按场景裁剪。"""

from __future__ import annotations

from pathlib import Path

from .paths import rules_dir


def load_style_guide(root: str | Path | None = None) -> str:
    path = rules_dir(root) / "style_guide.md"
    if not path.is_file():
        raise FileNotFoundError(f"缺少风格规范：{path}")
    return path.read_text(encoding="utf-8-sig")


def get_style_guide(root: str | Path | None = None) -> str:
    """整篇注入文体规范（不再按场景裁剪章节）。"""
    return load_style_guide(root)
