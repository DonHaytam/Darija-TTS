#!/usr/bin/env python
"""Safeguard: TTS training data loader.

Mission: decouple license gating from technical eligibility.

The training pipeline must:
- read only from outputs/tts_training_authorized/,
- reject records without confirmed training authorization,
- display a clear error if unresolved-license records are included,
- save source / license / consent provenance in the training manifest,
- never silently fall back to technical candidates.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from v2_training_views import (
    PENDING_CONSENT_STATUSES,
    PENDING_TRANSCRIPT_STATUSES,
    TRAINABLE_TRANSCRIPT_STATUSES,
    rights_of,
)

ROOT = Path(__file__).resolve().parents[1]
AUTHORIZED_DIR = ROOT / "outputs/tts_training_authorized"
TECHNICAL_CANDIDATES_DIR = ROOT / "outputs/tts_technical_candidates"
TRAINED_DIR = ROOT / "outputs/tts_training_verified"
AUTHORIZED_METADATA = AUTHORIZED_DIR / "metadata.csv"
TRAINING_MANIFEST = AUTHORIZED_DIR / "training_manifest.json"

class TrainingAuthorizationError(RuntimeError):
    """Raised when a training dataset contains unauthorized / unverified records."""


def _read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_training_record(r: dict) -> list[str]:
    """Return a list of blocking problems for one training record (empty == OK)."""
    problems: list[str] = []
    ts = (r.get("transcription_status") or "").strip()
    if ts not in TRAINABLE_TRANSCRIPT_STATUSES:
        problems.append("transcript_not_verified")
    if ts in PENDING_TRANSCRIPT_STATUSES:
        problems.append("transcript_pending")
    rights = rights_of(r)
    if not rights["cleared"]:
        problems.append("rights_not_cleared")
    if (r.get("audio_status") or "").strip() != "approved":
        problems.append("audio_not_approved")
    if not (r.get("text_tts") or "").strip():
        problems.append("empty_text")
    return problems


def load_training_dataset(base_dir=None, allow_technical_candidates: bool = False):
    base_dir = Path(base_dir) if base_dir is not None else AUTHORIZED_DIR
    base = base_dir.resolve()
    if base != AUTHORIZED_DIR.resolve() and not allow_technical_candidates:
        raise TrainingAuthorizationError(
            "Training data source rejected: only outputs/tts_training_authorized/ may be used. "
            f"Requested directory: {base}"
        )
    rows = _read_rows(base / "metadata.csv")
    blocked = []
    for r in rows:
        problems = check_training_record(r)
        if problems:
            blocked.append((r.get("sample_id") or "", problems))
    if blocked:
        sample_ids = ", ".join(f"{sid}({probs})" for sid, probs in blocked[:20])
        raise TrainingAuthorizationError(
            f"Training dataset rejected: {len(blocked)} unauthorized record(s) detected. Samples: {sample_ids}"
        )

    duration_hours = sum(float(r.get("duration_seconds") or 0) for r in rows) / 3600
    sources: dict[str, int] = {}
    for r in rows:
        src = r.get("source") or "unknown"
        sources[src] = sources.get(src, 0) + 1
    manifest = {
        "dataset": "darija-tts-tts_training_authorized",
        "source_of_truth": "outputs/tts_training_authorized/metadata.csv",
        "total_records": len(rows),
        "total_duration_hours": round(duration_hours, 4),
        "sources": sources,
        "training_provenance_per_record": [
            {
                "sample_id": (r.get("sample_id") or ""),
                "source": (r.get("source") or ""),
                "license": (r.get("license") or ""),
                "license_status": (r.get("license_status") or ""),
                "consent_status": (r.get("consent_status") or ""),
                "audio_sha256": (r.get("audio_sha256") or ""),
                "text_hash": (r.get("text_hash") or ""),
                "validation_status": (r.get("validation_status") or ""),
                "transcription_status": (r.get("transcription_status") or ""),
            }
            for r in rows
        ],
        "safety": {
            "only_authorized_dir": True,
            "technical_candidates_allowed": False,
            "unresolved_license_records_included": False,
        },
    }
    TRAINING_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows, manifest


if __name__ == "__main__":
    try:
        rows, manifest = load_training_dataset()
    except TrainingAuthorizationError as e:
        print(f"TRAINING DATASET BLOCKED: {e}")
        raise SystemExit(2)
    print(json.dumps({
        "status": "ok",
        "records": len(rows),
        "duration_hours": manifest["total_duration_hours"],
        "sources": manifest["sources"],
    }, ensure_ascii=False, indent=2))
    raise SystemExit(0)
