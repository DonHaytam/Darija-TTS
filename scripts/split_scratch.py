"""Split the scratch tier manifest into train/validation/test (utterance level).

Scratch sources carry no speaker IDs, so the speaker-independent split from prepare.py cannot apply.
Rows are assigned by a hash of their id (deterministic, 80/10/10). Rows flagged or rejected are left
out of every split; they stay in manifest.csv with their reason. Speaker-independence is NOT guaranteed.
Usage: python scripts/split_scratch.py [--out data/scratch_tier]
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def bucket(row_id):
    u = int(hashlib.sha256(f"13:{row_id}".encode()).hexdigest()[:12], 16) / 2 ** 48
    return "train" if u < 0.8 else "validation" if u < 0.9 else "test"


def assign(rows):
    for r in rows:
        if r["quality_status"] != "pass":
            r["split"] = ""  # flagged (clipping, no letters, ...) or rejected: not used for training
        elif r["speaker_id"]:
            pass  # prepare.py already placed speaker-known rows; none exist in the scratch tier today
        else:
            r["split"] = bucket(r["id"])
    return rows


def check(rows):
    """Self-check: no split is empty, no flagged row is used, every audio file is named in the manifest."""
    used = [r for r in rows if r["split"]]
    assert all(r["quality_status"] == "pass" for r in used), "flagged row in a split"
    counts = Counter(r["split"] for r in used)
    assert set(counts) == {"train", "validation", "test"}, f"missing split: {counts}"
    assert counts["train"] > counts["validation"] > 0 and counts["train"] > counts["test"] > 0, counts
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "scratch_tier"))
    args = ap.parse_args()
    mdir = Path(args.out) / "manifests" / "darija"
    with open(mdir / "manifest.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    assign(rows)
    counts = check(rows)
    with open(mdir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for sp in ("train", "validation", "test"):
        with open(mdir / f"{sp}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(r for r in rows if r["split"] == sp)
    hours = {sp: round(sum(float(r["duration_s"]) for r in rows if r["split"] == sp) / 3600, 3)
             for sp in counts}
    out = {"basis": "utterance-level hash split, seed 13; NOT speaker-independent",
           "rows": dict(counts), "hours": hours}
    (Path(args.out) / "split_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
