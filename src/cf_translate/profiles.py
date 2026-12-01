"""剧情档案缓存：按源文件内容 SHA256 落盘，支持改名命中与断点续跑。

缓存只描述「这份正文被提炼出了什么」，与文件名无关：

* 源文件改名、内容不变 → 命中同一份缓存，不重跑分析；
* 源文件内容变化 → SHA 变化，自然落到新缓存，旧缓存可在清理时删掉；
* 中途停止 → ``chunks_done`` 记录已完成的分块数，再次初始化可继续。

一个文件一个任务之后，缓存键必须是内容而不只是路径，否则同名不同目录、
或同名但内容已改的文件会互相污染。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .profile import PROFILE_VERSION
from .paths import get_project_root, profiles_dir


def source_sha256(path: str | Path) -> str:
    """源文件内容哈希；读不到时返回空串，调用方据此跳过缓存。"""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()


def _cache_path(sha: str, root: str | Path | None = None) -> Path | None:
    token = str(sha or "").strip()
    if len(token) != 64 or any(ch not in "0123456789abcdef" for ch in token):
        return None
    return profiles_dir(root) / f"{token}.json"


def load_profile_cache(sha: str, root: str | Path | None = None) -> dict[str, Any] | None:
    path = _cache_path(sha, root)
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def save_profile_cache(
    sha: str,
    *,
    source_path: str,
    profile: dict[str, Any],
    chunks_done: int,
    chunks_total: int,
    task_id: str = "",
    root: str | Path | None = None,
) -> bool:
    path = _cache_path(sha, root)
    if path is None:
        return False
    if not isinstance(profile, dict):
        return False
    # 记下哪些任务用过这份缓存：任务全部删完后，缓存就没人要了，可以清掉。
    previous = load_profile_cache(sha, root) or {}
    used_by = [
        str(item)
        for item in (previous.get("task_ids") or [])
        if str(item) and str(item) != str(task_id)
    ]
    if task_id:
        used_by.append(str(task_id))
    payload = {
        "profile_version": PROFILE_VERSION,
        "source_sha256": sha,
        "source_path": source_path,
        "completed": chunks_done >= chunks_total,
        "chunks_done": max(0, int(chunks_done)),
        "chunks_total": max(0, int(chunks_total)),
        "profile": profile,
        "task_ids": used_by,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    try:
        temp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
    return True


def delete_profile_cache(sha: str, root: str | Path | None = None) -> bool:
    path = _cache_path(sha, root)
    if path is None or not path.is_file():
        return False
    path.unlink()
    return True


def register_task(sha: str, task_id: str, root: str | Path | None = None) -> bool:
    """命中缓存时登记任务归属，供删除任务时判断缓存是否还有用户。"""
    if not task_id:
        return False
    payload = load_profile_cache(sha, root)
    if payload is None:
        return False
    used_by = [str(item) for item in (payload.get("task_ids") or []) if str(item)]
    if task_id in used_by:
        return False
    used_by.append(str(task_id))
    payload["task_ids"] = used_by
    path = _cache_path(sha, root)
    if path is None:
        return False
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return True


def release_task(task_id: str, root: str | Path | None = None) -> int:
    """任务删除后从各缓存摘掉它的归属；摘空的缓存一并删除。

    没有 ``task_ids`` 字段的旧缓存视为「来源不明」，不删，避免误伤其他任务。
    返回被删除的缓存文件数。
    """
    if not task_id:
        return 0
    base = profiles_dir(root)
    if not base.is_dir():
        return 0
    removed = 0
    for path in sorted(base.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        used_by = payload.get("task_ids")
        if not isinstance(used_by, list):
            continue          # 旧缓存没有归属信息，保持原样
        remaining = [str(item) for item in used_by if str(item) != task_id]
        if remaining == [str(item) for item in used_by]:
            continue
        if not remaining:
            path.unlink()
            removed += 1
            continue
        payload["task_ids"] = remaining
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return removed
