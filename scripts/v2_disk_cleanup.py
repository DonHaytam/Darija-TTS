#!/usr/bin/env python
"""Inventaire et nettoyage traceable du disque pour darija-tts.

Par defaut : dry-run. Avec --apply : supprime uniquement les elements
verifies comme integres, re-telechargeables ou caches, apres avoir ecrit
un manifeste SHA-256.

Ne touche jamais :
  outputs/tts_final, outputs/tts_v2, outputs/splits, outputs/splits_v2,
  data/raw, data/processed/audio, data/processed/human_work,
  data/processed/metadata.csv, reports/*.md, scripts/, src/, tests/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MANIFEST_CSV = REPORTS / "disk_cleanup_manifest.csv"
MANIFEST_JSON = REPORTS / "disk_cleanup_manifest.json"

PROTECTED_PREFIXES = [
    "outputs/tts_final",
    "outputs/tts_v2",
    "outputs/splits",
    "outputs/splits_v2",
    "data/raw",
    "data/processed/audio",
    "data/processed/human_work",
    "data/processed/metadata.csv",
    "scripts",
    "src",
    "tests",
    "configs",
    "docs",
]


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_files(p: Path):
    return sorted(x for x in p.rglob("*") if x.is_file())


def verify_release_checksums(release: str):
    path = ROOT / release / "checksums.json"
    checksums = json.loads(path.read_text(encoding="utf-8"))
    bad = []
    for relpath, expected in checksums.items():
        target = ROOT / relpath
        if not target.is_file():
            bad.append((relpath, "missing"))
        elif sha256_file(target) != expected:
            bad.append((relpath, "hash_mismatch"))
    return len(checksums), bad


def verify_v2_audio():
    with (ROOT / "outputs/tts_v2/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    missing = [r["sample_id"] for r in rows if not (ROOT / r["audio_path"]).is_file()]
    return len(rows), missing


def parquet_rows(path: Path) -> int:
    return sum(pq.ParquetFile(p).metadata.num_rows for p in sorted(path.glob("*.parquet")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    # 1) Verifications prealables.
    v1_n, v1_bad = verify_release_checksums("outputs/tts_final")
    v2_n, v2_bad = verify_release_checksums("outputs/tts_v2")
    rows, missing = verify_v2_audio()
    print(f"v1 checksums: {v1_n} bad={v1_bad}")
    print(f"v2 checksums: {v2_n} bad={v2_bad}")
    print(f"v2 metadata rows: {rows} missing audio: {len(missing)}")
    if v1_bad or v2_bad or missing:
        raise SystemExit("Verification echouee : nettoyage annule.")

    candidates = [
        {
            "path": "data/staging_v2/anassdabaghi_tts_darija/data",
            "category": "parquet_integrated",
            "reason": "6 shards anassdabaghi deja ingeres (29,824/29,824 lignes) ; re-telechargeables depuis Hugging Face",
            "expected_rows": 29824,
        },
        {
            "path": "data/staging_v2/kandir_darija_tts_clean/data",
            "category": "parquet_integrated",
            "reason": "6 shards train KandirResearch ingeres (19,976/19,976) + 1 shard test non utilise (1,056) ; re-telechargeables",
            "expected_rows": 21032,
        },
        {
            "path": "data/staging_v2/_smoke_anass",
            "category": "test_artifact",
            "reason": "sortie de test de fumee (20 lignes) sans role dans la release",
        },
        {
            "path": "data/staging_v2/_smoke_anass2",
            "category": "test_artifact",
            "reason": "sortie de test de fumee (50 lignes) sans role dans la release",
        },
        {
            "path": "data/staging_v2/anassdabaghi_tts_darija/.cache",
            "category": "download_cache",
            "reason": "cache de telechargement Hugging Face local, metadata seulement",
        },
        {
            "path": "data/staging_v2/kandir_darija_tts_clean/.cache",
            "category": "download_cache",
            "reason": "cache de telechargement Hugging Face local, metadata seulement",
        },
    ]

    # Caches Python locaux.
    for p in sorted(ROOT.rglob("__pycache__")):
        if p.is_dir():
            candidates.append({
                "path": rel(p),
                "category": "python_cache",
                "reason": "cache bytecode Python regenerable",
            })
    if (ROOT / ".pytest_cache").is_dir():
        candidates.append({
            "path": ".pytest_cache",
            "category": "python_cache",
            "reason": "cache pytest regenerable",
        })

    # 2) Construction du manifeste.
    entries = []
    for cand in candidates:
        p = ROOT / cand["path"]
        if not p.exists():
            continue
        if cand["category"] != "python_cache" and any(rel(p).startswith(pref) for pref in PROTECTED_PREFIXES):
            raise SystemExit(f"chemin protege dans les candidats: {rel(p)}")
        if p.is_file():
            files = [p]
        else:
            files = dir_files(p)
        if not files:
            continue
        if cand["category"] == "parquet_integrated":
            actual = parquet_rows(p)
            if actual != cand["expected_rows"]:
                raise SystemExit(
                    f"lignes parquet inattendues pour {rel(p)}: {actual} != {cand['expected_rows']}"
                )
            cand["verification"] = f"rows={actual} (attendu {cand['expected_rows']})"
        else:
            cand["verification"] = f"files={len(files)}"
        for f in files:
            entries.append({
                "path": rel(f),
                "category": cand["category"],
                "bytes": f.stat().st_size,
                "sha256": sha256_file(f),
                "reason": cand["reason"],
                "verification": cand["verification"],
                "action": "delete" if args.apply else "planned_delete",
            })
        cand["bytes"] = sum(f.stat().st_size for f in files)
        cand["files"] = len(files)

    total_bytes = sum(e["bytes"] for e in entries)
    total_files = len(entries)

    MANIFEST_CSV.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["path", "category", "bytes", "sha256", "reason", "verification", "action"],
            extrasaction="ignore",
        )
        w.writeheader()
        for e in entries:
            w.writerow(e)

    summary = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "mode": "apply" if args.apply else "dry_run",
        "protected_checks": {
            "v1_checksums_verified": v1_n,
            "v2_checksums_verified": v2_n,
            "v2_rows": rows,
            "v2_missing_audio": len(missing),
        },
        "candidates": [
            {k: v for k, v in c.items() if k in ("path", "category", "reason", "verification", "bytes", "files")}
            for c in candidates
        ],
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 4),
    }
    MANIFEST_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.apply:
        print("\nDRY-RUN : aucun fichier supprime. Relancer avec --apply.")
        return 0

    # 3) Suppression.
    deleted = 0
    freed = 0
    for cand in candidates:
        p = ROOT / cand["path"]
        if not p.exists():
            continue
        if p.is_file():
            size = p.stat().st_size
            p.unlink()
            deleted += 1
            freed += size
        else:
            for f in dir_files(p):
                size = f.stat().st_size
                f.unlink()
                deleted += 1
                freed += size
            # supprime les repertoires vides en profondeur
            for d in sorted([x for x in p.rglob("*") if x.is_dir()], key=lambda x: -len(x.parts)):
                try:
                    d.rmdir()
                except OSError:
                    pass
            try:
                p.rmdir()
            except OSError:
                pass

    free = shutil.disk_usage(ROOT).free
    result = {
        "deleted_files": deleted,
        "freed_bytes": freed,
        "freed_gb": round(freed / 1e9, 4),
        "free_bytes_after": free,
        "free_gb_after": round(free / 1e9, 3),
    }
    (REPORTS / "disk_cleanup_apply_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
