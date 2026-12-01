"""项目路径解析。

所有模块都通过 ``get_project_root`` 获取根目录；测试用 ``CF_PROJECT_ROOT``
环境变量或显式 ``root`` 参数把数据隔离到临时目录。
"""

from __future__ import annotations

import os
from pathlib import Path


_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent


def get_project_root(root: str | Path | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser().resolve()
    env_root = os.environ.get("CF_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return _DEFAULT_ROOT


def release_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "data" / "release"


def staging_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "data" / "staging"


def staging_batches_dir(root: str | Path | None = None) -> Path:
    """提炼草稿的自增批次目录（多人并行提炼互不冲突，可整体进 Git）。"""
    return staging_dir(root) / "batches"


def staging_edits_path(root: str | Path | None = None) -> Path:
    """历史词库条目的本地改动（单文件，只保留最新状态）。

    词库 ``data/release/`` 是上游拉取的基线，本地永不直接改；所有对历史
    条目的编辑 / 删除都记在这里，并入词库时才真正写回基线。
    """
    return staging_dir(root) / "edits.json"


def tasks_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "data" / "tasks"


def runtime_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "data" / "runtime"


def translations_dir(root: str | Path | None = None) -> Path:
    """已确认并导出的最终译文，长期资产。"""
    return get_project_root(root) / "output" / "translations"


def working_translations_dir(root: str | Path | None = None) -> Path:
    """翻译工作区：逐句原文、译稿、QA 与确认状态都在这里滚动更新。

    未确认的稿件不进 output，避免半成品混进产物目录。
    """
    return get_project_root(root) / "data" / "runtime" / "translations"


def profiles_dir(root: str | Path | None = None) -> Path:
    """剧情档案缓存目录，按源文件内容 SHA256 命名。"""
    return get_project_root(root) / "data" / "profiles"


def checkups_dir(root: str | Path | None = None) -> Path:
    """任务命中报告（体检单）目录，属于个人输出，默认不进 Git。"""
    return get_project_root(root) / "output" / "checkups"


def input_extract_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "input" / "to_extract"


def input_translate_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "input" / "to_translate"


def rules_dir(root: str | Path | None = None) -> Path:
    return get_project_root(root) / "rules"


def revision_path(root: str | Path | None = None) -> Path:
    """极简 revision 文件（只存一个递增整数）。"""
    return runtime_dir(root) / "revision.txt"


def last_injections_path(root: str | Path | None = None) -> Path:
    """最近实机动态注入快照（供前端左栏展示）。"""
    return runtime_dir(root) / "last_injections.json"


def web_dir() -> Path:
    return PACKAGE_DIR / "web"


def web_index_path() -> Path:
    return web_dir() / "app.html"


def ensure_project_layout(root: str | Path | None = None) -> Path:
    base = get_project_root(root)
    for path in (
        release_dir(base),
        staging_dir(base),
        staging_batches_dir(base),
        tasks_dir(base),
        runtime_dir(base),
        translations_dir(base),
        working_translations_dir(base),
        profiles_dir(base),
        checkups_dir(base),
        input_extract_dir(base),
        input_translate_dir(base),
        rules_dir(base),
    ):
        path.mkdir(parents=True, exist_ok=True)
    return base