#!/usr/bin/env python
"""Workflow de revue humaine des transcriptions source_subtitle_unverified (v2)."""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "outputs/tts_v2/metadata.csv"
OUT = ROOT / "reports/training_readiness/transcription_review_progress.csv"

STATUSES = [
    "pending_review",
    "verified",
    "minor_correction",
    "major_correction",
    "unintelligible",
    "rejected",
]
USABLE_FOR_TRAINING = {"verified"}


def load_unverified():
    rows = []
    with META.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("transcription_status") == "source_subtitle_unverified" or (
                not (r.get("transcription_status") or "").strip()
            ):
                rows.append(r)
    return rows


def initial_progress():
    rows = []
    for r in load_unverified():
        rows.append({
            "sample_id": r["sample_id"],
            "source": r["source"],
            "speaker_group": r["speaker_group"],
            "audio_path": r["audio_path"],
            "original_transcript": r["text_original"],
            "corrected_transcript": "",
            "status": "pending_review",
            "reviewer_id": "",
            "review_timestamp": "",
            "review_notes": "",
            "original_transcript_preserved": "true",
            "audio_sha256": r.get("audio_sha256") or "",
            "text_hash": r.get("text_hash") or "",
            "auto_approved": "false",
            "auto_approved_reason": "",
            "created_from_status": r.get("transcription_status") or "source_subtitle_unverified",
            "blocked_for_training": "true" if r.get("transcription_status") == "source_subtitle_unverified" else "false",
        })
    return rows


def submit_human_review(progress_rows, sample_id, status, corrected, reviewer, notes, timestamp):
    if status not in STATUSES:
        raise ValueError(f"statut inconnu: {status}")
    row = next((x for x in progress_rows if x["sample_id"] == sample_id), None)
    if row is None:
        raise KeyError(sample_id)
    if row["status"] != "pending_review":
        raise ValueError(f"revue impossible depuis l'etat {row['status']}")
    row["status"] = status
    row["corrected_transcript"] = corrected
    row["reviewer_id"] = reviewer
    row["review_timestamp"] = timestamp
    row["review_notes"] = notes
    row["auto_approved"] = "false"
    row["auto_approved_reason"] = "human decision only"
    row["blocked_for_training"] = "false" if status in USABLE_FOR_TRAINING else "true"
    return row


def main() -> int:
    rows = initial_progress()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    progress = {
        "total_unverified_at_start": len(rows),
        "pending_review": sum(1 for r in rows if r["status"] == "pending_review"),
        "usable_for_training": sum(1 for r in rows if r["blocked_for_training"] == "false"),
        "statuses": {s: sum(1 for r in rows if r["status"] == s) for s in STATUSES},
    }
    print(json.dumps(progress, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import json
    raise SystemExit(main())
