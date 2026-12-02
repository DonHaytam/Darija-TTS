#!/usr/bin/env python
"""Audit finale recursive du projet darija-tts -> raport + inventaire JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache",
    ".ipynb_checkpoints", "node_modules", ".git", ".venv", "venv", "env",
    ".idea", ".vscode",
}
TEMP_SUFFIXES = {".pyc", ".pyo", ".tmp", ".part", ".bak", ".swp", ".DS_Store"}
KEEP_PREFIXES = (
    "outputs/tts_final/", "outputs/tts_v2/", "outputs/splits",
    "outputs/splits_v2/", "outputs/audio/", "outputs/metadata/",
    "data/raw/", "src/", "tests/", "configs/", "docs/", "scripts/",
    "resources/", ".git/",
)
KEEP_FILES = ("README", "requirements", "pyproject.toml", "setup", "LICENSE", "NOTICE.md")


def classify(rel: str) -> str:
    r = rel.replace("\\", "/")
    if any(r.startswith(p) for p in KEEP_PREFIXES):
        return "KEEP"
    parts = r.split("/")
    if any(p in ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache",
                 ".ipynb_checkpoints", "node_modules", ".venv", "venv", "env") for p in parts):
        return "DELETE"
    last = parts[-1]
    if last == ".DS_Store":
        return "DELETE"
    if last.startswith(".tmp") or last.startswith(".part") or last.endswith(".pyc") or last.endswith(".pyo"):
        return "DELETE"
    top = parts[0] if parts else ""
    if top == "backups":
        return "ARCHIVE"
    if top == "data" and len(parts) > 1 and parts[1] == "processed" and parts[2:3] == ["splits_archived_2026-12-01"]:
        return "ARCHIVE"
    if top == "data" and len(parts) > 1 and parts[1] == "processed" and parts[2:3] == ["tts_final_v2"]:
        return "ARCHIVE"
    if top == "reports" and "qc" not in parts and "final" not in parts and "cleanup" not in parts and "phase" not in parts and "source" not in parts and "speaker" not in parts and "quality" not in parts and "diversity" not in parts and "existing" not in parts and "remaining" not in parts and "expansion" not in parts and "final_dataset" not in parts and "recovery" not in parts and "post" not in parts and "final_cleanup" not in parts:
        return "KEEP"
    return "REVIEW"


def main() -> dict:
    files = []
    for p in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        if p.is_file():
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            cls = classify(rel)
            files.append({
                "path": rel,
                "size_bytes": p.stat().st_size,
                "size_mb": round(p.stat().st_size / 1e6, 2),
                "classification": cls,
            })
    return {"root": str(ROOT), "count": len(files), "files": files}


if __name__ == "__main__":
    inv = main()
    (ROOT / "reports" / "final_cleanup_audit_inventory.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from collections import Counter
    print(json.dumps({
        "count": inv["count"],
        "by_class": dict(Counter(f["classification"] for f in inv["files"])),
        "by_top": {},
    }, ensure_ascii=False, indent=2))
    by_top = {}
    for f in inv["files"]:
        top = f["path"].split("/")[0]
        by_top[top] = by_top.get(top, 0) + 1
    print("by_top:", json.dumps(by_top, ensure_ascii=False, indent=2))
