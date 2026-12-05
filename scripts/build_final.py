"""Build data/final_darija_tts/ from the Phase 1 Darija manifest (data/processed/manifests/darija/manifest.csv).

Includes LICENSE_UNCLEAR rows (Tachelhiyt-Darija Darija side) by user decision; license_status stays on every row.
Tachelhiyt zgh side is not read. Original data/processed files are only read, never modified.
Refuses to run if data/final_darija_tts/ already exists.
"""
import csv
import json
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "final_darija_tts"
REVISION = {"dvoice_darija_v1_1": "da9cb9f121368aaf3014f147d58ba4c31c5fdacf",
            "tachelhiyt_darija": "59e75e9103ffb1351f4033f6e06ab5333f31df0f"}
LICENSE_STATUS = {"dvoice_darija_v1_1": "LICENSE_VERIFIED", "tachelhiyt_darija": "LICENSE_UNCLEAR"}
SPLITS = ("train", "validation", "test")
FIELDS = ["audio_path", "original_audio_path", "text", "original_text", "normalized_text", "speaker_id",
          "source_dataset", "source_revision", "original_record_id", "duration", "sample_rate", "channels",
          "language", "dialect", "quality_status", "rejection_reason", "license", "license_status", "split"]


def row_out(r, bucket, audio_rel):
    return {"audio_path": audio_rel, "original_audio_path": f"data/processed/{r['audio_path']}",
            "text": r["text"], "original_text": r["text"], "normalized_text": r["text"],
            "speaker_id": r["speaker_id"], "source_dataset": r["source"],
            "source_revision": REVISION[r["source"]], "original_record_id": r["id"],
            "duration": r["duration_s"], "sample_rate": r["sample_rate"], "channels": 1,
            "language": r["language"], "dialect": r["dialect"], "quality_status": r["quality_status"],
            "rejection_reason": r["quality_notes"], "license": r["license"],
            "license_status": LICENSE_STATUS[r["source"]], "split": bucket}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing {OUT}")
    src_rows = list(csv.DictReader(open(SRC / "manifests/darija/manifest.csv", encoding="utf-8")))
    kept, review, rejected = [], [], []
    for r in src_rows:
        if r["quality_status"] == "rejected":
            rejected.append(row_out(r, "", ""))
        elif r["quality_status"] == "flagged":
            review.append(row_out(r, "", ""))
        else:
            split = r["split"] if r["split"] in SPLITS else "unassigned"
            spk = re.sub(r"[^A-Za-z0-9_-]", "_", r["speaker_id"]) or "unassigned"
            audio_rel = f"audio/{spk}/{r['id']}.wav"
            dst = OUT / audio_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SRC / r["audio_path"], dst)
            kept.append(row_out(r, split, audio_rel))

    OUT.joinpath("metadata").mkdir(parents=True)
    write_csv(OUT / "metadata/metadata.csv", kept)
    for s in (*SPLITS, "unassigned"):
        write_csv(OUT / f"metadata/{s}.csv", [k for k in kept if k["split"] == s])
    write_csv(OUT / "metadata/review.csv", review)
    write_csv(OUT / "metadata/rejected.csv", rejected)

    # Self-checks: paths exist, no speaker in two splits, unassigned never in a split.
    assert all((OUT / k["audio_path"]).is_file() for k in kept), "missing audio"
    spk_split = {}
    for k in kept:
        if k["split"] in SPLITS:
            assert spk_split.setdefault(k["speaker_id"], k["split"]) == k["split"], f"speaker leak {k['speaker_id']}"
    hours = lambda rows: round(sum(float(k["duration"]) for k in rows) / 3600, 3)
    by_split = {s: {"rows": sum(k["split"] == s for k in kept), "hours": hours([k for k in kept if k["split"] == s])}
                for s in (*SPLITS, "unassigned")}
    stats = {"kept": len(kept), "review": len(review), "rejected": len(rejected),
             "hours_kept": hours(kept), "by_split": by_split,
             "by_source": dict(Counter(k["source_dataset"] for k in kept)),
             "speakers_in_splits": len(spk_split)}
    (OUT / "quality_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (OUT / "dataset_manifest.json").write_text(json.dumps({
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": "data/processed/manifests/darija/manifest.csv",
        "license_audit": "outputs/reports/license_audit.csv",
        "conversions": "none; audio copied byte-for-byte from data/processed (16 kHz mono PCM_16 from Phase 1 prepare.py, resample_poly)",
        "license_status_policy": "LICENSE_UNCLEAR rows included per user decision; see outputs/reports/execution_log.md",
        "stats": stats}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
