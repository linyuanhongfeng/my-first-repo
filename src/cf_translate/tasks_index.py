"""任务档案索引：把 ``data/tasks/*.json`` 读成管理台可渲染的进度视图。

任务文件由提炼 / 翻译两条线的外部工具写入；本模块只做只读投影，不做
状态机推进，因此缺字段时一律降级展示而不是报错。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .paths import tasks_dir


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _kind_of(task: dict[str, Any], stem: str) -> str:
    kind = str(task.get("kind") or task.get("route") or "").strip()
    if kind in {"translate", "extract"}:
        return kind
    if stem.startswith("tr_") or stem.startswith("translate"):
        return "translate"
    return "extract"


def _progress_of(task: dict[str, Any]) -> dict[str, Any]:
    total = task.get("total") or task.get("chunk_count") or task.get("group_count")
    done = task.get("done") or task.get("completed")
    if not isinstance(total, int):
        chunks = task.get("chunks")
        groups = task.get("groups")
        rows = chunks if isinstance(chunks, list) else groups if isinstance(groups, list) else []
        total = len(rows)
        done = sum(
            1
            for row in rows
            if isinstance(row, dict)
            and str(row.get("status") or "") in {"done", "completed", "submitted", "approved"}
        )
    total = int(total or 0)
    done = int(done or 0)
    percent = round((done / total) * 100, 1) if total else 0.0
    return {"total": total, "done": done, "percent": percent}


def _rows_of(task: dict[str, Any]) -> list[dict[str, Any]]:
    raw = None
    for key in ("chunks", "groups", "steps", "blocks"):
        value = task.get(key)
        if isinstance(value, list) and value:
            raw = value
            break
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(raw or []):
        if not isinstance(row, dict):
            continue
        status = str(row.get("status") or "pending")
        rows.append(
            {
                "index": int(row.get("index", row.get("chunk_index", row.get("group_index", index))) or index),
                "label": str(
                    row.get("label")
                    or row.get("title")
                    or row.get("chunk_name")
                    or row.get("group_name")
                    or f"#{index + 1}"
                ),
                "status": status,
                "chars": int(row.get("chars", row.get("char_count", 0)) or 0),
                "hits": int(row.get("hit_count", row.get("hits", 0)) or 0),
                "group": int(row.get("group_index", row.get("group", 0)) or 0),
            }
        )
    return rows


def _view(task: dict[str, Any], path: Path) -> dict[str, Any]:
    stem = path.stem
    kind = _kind_of(task, stem)
    task_id = str(task.get("task_id") or task.get("id") or stem)
    file_name = str(
        task.get("file_name")
        or task.get("source_file")
        or task.get("source_path")
        or task.get("doc_name")
        or ""
    )
    phase = str(task.get("phase") or task.get("stage") or task.get("status") or "")
    rows = _rows_of(task)
    progress = _progress_of(task)
    qa = task.get("qa_summary") if isinstance(task.get("qa_summary"), dict) else {}
    hits = task.get("hits") if isinstance(task.get("hits"), dict) else {}
    profile = task.get("document_profile") if isinstance(task.get("document_profile"), dict) else {}
    return {
        "task_id": task_id,
        "kind": kind,
        "file_name": file_name,
        "phase": phase,
        "status": phase or ("completed" if progress["percent"] >= 100 else "in_progress"),
        "progress": progress,
        "rows": rows,
        "qa_summary": qa,
        "hits": hits,
        "document_profile": profile,
        "created_at": str(task.get("created_at") or ""),
        "updated_at": str(
            task.get("updated_at")
            or task.get("submitted_at")
            or _mtime_iso(path)
        ),
        "raw": task,
    }


def _mtime_iso(path: Path) -> str:
    try:
        from datetime import datetime

        return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(
            timespec="seconds"
        )
    except OSError:
        return ""


def list_tasks(root: str | Path | None = None) -> dict[str, Any]:
    base = tasks_dir(root)
    views: list[dict[str, Any]] = []
    if base.is_dir():
        for path in sorted(base.glob("*.json")):
            task = _read_json(path)
            if not task:
                continue
            views.append(_view(task, path))
    views.sort(
        key=lambda item: (item.get("updated_at") or "", item.get("task_id") or ""),
        reverse=True,
    )
    counts = {"extract": 0, "translate": 0, "completed": 0}
    for view in views:
        counts[view["kind"]] = counts.get(view["kind"], 0) + 1
        if view["status"] == "completed" or view["progress"]["percent"] >= 100:
            counts["completed"] += 1
    return {"ok": True, "tasks": views, "total": len(views), "counts": counts}


def _find_path(task_id: str, root: str | Path | None = None) -> Path | None:
    safe = re.sub(r"[^0-9A-Za-z_\-]", "", str(task_id or ""))
    if not safe:
        return None
    base = tasks_dir(root)
    direct = base / f"{safe}.json"
    if direct.is_file():
        return direct
    for path in base.glob("*.json") if base.is_dir() else []:
        payload = _read_json(path)
        if str(payload.get("task_id") or payload.get("id") or "") == str(task_id):
            return path
    return None


def get_task(task_id: str, root: str | Path | None = None) -> dict[str, Any]:
    path = _find_path(task_id, root)
    if path is None:
        raise FileNotFoundError(f"任务不存在：{task_id}")
    return {"ok": True, "task": _view(_read_json(path), path)}


def delete_task(task_id: str, root: str | Path | None = None) -> dict[str, Any]:
    path = _find_path(task_id, root)
    if path is None:
        raise FileNotFoundError(f"任务不存在：{task_id}")
    path.unlink()
    from .revision import bump_revision

    return {"ok": True, "deleted": str(task_id), "revision": bump_revision(root)}