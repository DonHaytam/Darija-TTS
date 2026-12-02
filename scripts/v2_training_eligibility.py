#!/usr/bin/env python
"""Filtre d'eligibility TTS training + export du sous-ensemble fiable."""
from __future__ import annotations

import csv
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "outputs/tts_v2/metadata.csv"
TRAIN_DIR = ROOT / "outputs/tts_training_verified"
SPLIT_DIR = ROOT / "outputs/splits_training"
SPLIT_NAMES = ["train", "validation", "test"]
ELIGIBLE_SOURCES = {"doda_audio", "dvoice_darija"}
SPLIT_RANDOM_SEED = 42
ELIGIBLE_SPLIT_FIELDS = [
    "sample_id", "speaker_id", "speaker_group", "source", "duration_seconds",
    "audio_path", "text_original", "audio_sha256", "text_hash", "validation_status",
]
TRAIN_EXPORT_FIELDS = [
    "sample_id", "speaker_id", "speaker_group", "source", "duration_seconds",
    "audio_path", "text_original", "audio_sha256", "text_hash", "validation_status",
    "transcription_status", "consent_status", "license_status", "audio_status",
    "quality_status", "text_verified",
]
VERIFICATION_CATEGORIES = ["human_verified", "source_verified", "pending_review", "restricted"]
TRAINABLE_CATEGORIES = ["human_verified", "source_verified"]


def evaluate(r: dict):
    reasons = []
    if (r.get("audio_status") or "").strip() != "approved":
        reasons.append("audio_not_approved")
    if (r.get("transcription_status") or "") not in ("verified", "accepted_v1", "accepted_revalidated"):
        reasons.append("transcript_not_verified")
    if (r.get("consent_status") or "") not in ("not_applicable_public_dataset", "documented", "accepted_public"):
        reasons.append("consent_unresolved")
    if r["source"] not in ELIGIBLE_SOURCES:
        reasons.append("source_not_training_eligible")
    if not (0.55 <= float(r["duration_seconds"]) <= 15.05):
        reasons.append("duration_out_of_range")
    if not (r.get("text_tts") or "").strip():
        reasons.append("empty_text")
    if (r.get("license_status") or "") == "conflicting":
        reasons.append("license_conflict")
    return reasons


def category_of(r: dict) -> str:
    """Verification categories usable for training eligibility."""
    if (r.get("transcription_status") or "") in ("verified", "accepted_v1", "accepted_revalidated"):
        return "human_verified"
    if (r.get("transcription_status") or "") == "source_verified":
        return "source_verified"
    if (r.get("transcription_status") or "") in ("pending_review", "source_subtitle_unverified"):
        return "pending_review"
    return "restricted"


def main() -> int:
    eligible, excluded = [], []
    category_counts = {c: 0 for c in VERIFICATION_CATEGORIES}
    with META.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            reasons = evaluate(r)
            cat = category_of(r)
            category_counts[cat] = category_counts.get(cat, 0) + 1
            if reasons or cat not in TRAINABLE_CATEGORIES:
                excluded.append((r, reasons or ["category_not_trainable"]))
                continue
            eligible.append(r)

    duration_hours = sum(float(r["duration_seconds"]) for r in eligible) / 3600
    by_source = {}
    for r in eligible:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1

    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    audio_dir = TRAIN_DIR / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for r in eligible:
        src = ROOT / r["audio_path"]
        dst = audio_dir / (Path(r["sample_id"]).name + ".wav")
        if not dst.exists():
            shutil.copy2(src, dst)

    fieldnames = list(TRAIN_EXPORT_FIELDS)
    with (TRAIN_DIR / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in eligible:
            w.writerow({k2: r.get(k2, "") for k2 in fieldnames})

    stats = {
        "total_eligible": len(eligible),
        "total_duration_hours": round(duration_hours, 4),
        "eligible_sources": by_source,
        "verification_categories": category_counts,
        "single_speaker_config": {
            "description": "DODa identified-source rows (source label speakers) with verified transcripts",
            "rows": sum(1 for r in eligible if r["source"] == "doda_audio" and (r["speaker_id"] or "") not in ("", "unknown")),
        },
        "multi_speaker_config": {
            "rows": sum(1 for r in eligible if r["source"] == "dvoice_darija" or (r["source"] == "doda_audio" and (r["speaker_id"] or "") == "unknown")),
        },
        "criteria": [
            "audio_status_approved",
            "transcript_verified",
            "consent_ok",
            "source_training_eligible",
            "duration_in_range",
            "text_nonempty",
            "license_not_conflicting",
        ],
    }
    (TRAIN_DIR / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    ids = [r["sample_id"] for r in eligible]
    rng = random.Random(SPLIT_RANDOM_SEED)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    k_train = int(n * 0.80)
    k_val = int(n * 0.10)
    k_test = n - k_train - k_val
    assigned = {
        "train": shuffled[:k_train],
        "validation": shuffled[k_train:k_train + k_val],
        "test": shuffled[k_train + k_val:],
    }
    by_id = {r["sample_id"]: r for r in eligible}
    for split, part in assigned.items():
        with (SPLIT_DIR / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ELIGIBLE_SPLIT_FIELDS)
            w.writeheader()
            for sid in part:
                r = by_id[sid]
                w.writerow({k2: r.get(k2, "") for k2 in ELIGIBLE_SPLIT_FIELDS})
    split_stats = {
        "strategy": "deterministic_shuffle_from_eligible",
        "random_seed": SPLIT_RANDOM_SEED,
        "source_of_splits": "outputs/tts_training_verified/metadata.csv",
        "splits": {s: len(v) for s, v in assigned.items()},
        "total_eligible": n,
    }
    (SPLIT_DIR / "split_statistics.json").write_text(json.dumps(split_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "eligible_rows": len(eligible),
        "excluded_rows": len(excluded),
        "eligible_duration_hours": round(duration_hours, 4),
        "eligible_by_source": by_source,
        "training_dir": str(TRAIN_DIR),
        "splits": {s: len(v) for s, v in assigned.items()},
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
