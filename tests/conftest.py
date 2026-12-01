from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from cf_translate.matcher import Matcher
from cf_translate.paths import ensure_project_layout
from cf_translate.schema import now_iso


REPO_ROOT = Path(__file__).resolve().parents[1]


def write_release(
    root: Path,
    characters: list[dict] | None = None,
    terms: list[dict] | None = None,
    version: str = "1.0.0",
) -> dict:
    characters = characters or []
    terms = terms or []
    base = root / "data" / "release"
    base.mkdir(parents=True, exist_ok=True)
    (base / "characters.json").write_text(
        json.dumps(characters, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (base / "terms.json").write_text(
        json.dumps(terms, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    alias_count = sum(len(item.get("aliases") or []) for item in characters)
    manifest = {
        "version": version,
        "updated_at": now_iso(),
        "character_count": len(characters),
        "alias_count": alias_count,
        "term_count": len(terms),
        "notes": "",
    }
    (base / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


@pytest.fixture
def project_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "cf_project"
    ensure_project_layout(root)
    shutil.copytree(REPO_ROOT / "rules", root / "rules", dirs_exist_ok=True)
    monkeypatch.setenv("CF_PROJECT_ROOT", str(root))
    write_release(
        root,
        characters=[
            {
                "canonical": "ケーター",
                "target": "凯特",
                "aliases": [
                    {"src": "ケータ", "target": "小凯", "kind": "爱称"}
                ],
                "status": "approved",
            },
            {
                "canonical": "カグツチ",
                "target": "迦具土",
                "aliases": [],
                "status": "approved",
            },
        ],
        terms=[
            {
                "src": "ボム",
                "target": "炸弹",
                "domain": "机制",
                "ambiguous": False,
                "ambiguous_reason": "",
                "status": "approved",
            },
            {
                "src": "ドロップ",
                "target": "掉落",
                "domain": "机制",
                "ambiguous": False,
                "ambiguous_reason": "",
                "status": "approved",
            },
        ],
    )
    return root


@pytest.fixture
def matcher() -> Matcher:
    characters = [
        {
            "canonical": "ケーター",
            "target": "凯特",
            "aliases": [{"src": "ケータ", "target": "小凯", "kind": "爱称"}],
        },
        {"canonical": "カグツチ", "target": "迦具土", "aliases": []},
    ]
    terms = [
        {"src": "ハートパネル", "target": "心之面板", "domain": "机制"},
        {"src": "プロテクトブレイク", "target": "护盾破坏", "domain": "机制"},
        {"src": "フィーバータイム", "target": "狂热时间", "domain": "机制"},
        {"src": "マルチチェイン", "target": "多重连锁", "domain": "机制"},
        {"src": "ダメージパネルブレイク", "target": "伤害面板破坏", "domain": "机制"},
        {"src": "ボム", "target": "炸弹", "domain": "机制"},
        {"src": "ドロップ", "target": "掉落", "domain": "机制"},
        {"src": "ダメパネ", "target": "伤害面板", "domain": "机制"},
        {"src": "ブレイク", "target": "破坏", "domain": "机制"},
        {"src": "ヌルポン", "target": "努尔蓬", "domain": "专名"},
        {"src": "ラー", "target": "拉", "domain": "机制"},
        {"src": "ユニ", "target": "尤尼", "domain": "机制"},
    ]
    return Matcher(characters=characters, terms=terms)
