#!/usr/bin/env python
"""Bulk source-trust acceptance for public Darija TTS sources (v2 pending transcripts).

Mission: trust public Darija TTS sources and enable bulk transcript acceptance.

Policy:
- A transcript may be accepted as `source_trusted` when the original public dataset
  provenance is documented AND the technical integrity checks pass.
- Accepted records keep their original transcript text and audio; only the
  acceptance status / audit fields change.
- Source-trusted is a transcription-source status, NOT a human verification and NOT
  a legal clearance.
- Accepted source-trusted records are written to outputs/tts_source_trusted/ as
  technical candidates. They are NOT automatically part of the authorized training set.
"""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "outputs/tts_v2/metadata.csv"
SOURCE_TRUSTED_DIR = ROOT / "outputs/tts_source_trusted"

SOURCE_TRUST_SOURCES = ("anassdabaghi_tts_darija", "kandir_darija_tts_clean")
PROVENANCE_OK_SOURCES = ("anassdabaghi_tts_darija", "kandir_darija_tts_clean")
ACCEPTANCE_POLICY = "source_trusted_bulk_acceptance_v1"
ACCEPTED_STATUS = "source_trusted"
MIN_DURATION_S = 0.55
MAX_DURATION_S = 15.05


def provenance_ok(source: str) -> bool:
    return source in PROVENANCE_OK_SOURCES


def technical_checks_ok(r: dict) -> tuple[bool, str]:
    if (r.get("audio_status") or "").strip() != "approved":
        return False, "audio_not_approved"
    try:
        dur = float(r.get("duration_seconds") or 0)
    except (TypeError, ValueError):
        return False, "duration_invalid"
    if not (MIN_DURATION_S <= dur <= MAX_DURATION_S):
        return False, "duration_out_of_range"
    if not (r.get("text_tts") or "").strip():
        return False, "empty_text"
    if not (r.get("text_original") or "").strip():
        return False, "empty_transcript"
    if not (r.get("audio_path") or "").strip():
        return False, "missing_audio_path"
    return True, "ok"


def main() -> int:
    ts_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    with META.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("source") in SOURCE_TRUST_SOURCES and (r.get("transcription_status") or "") == "source_subtitle_unverified":
                rows.append(r)

    accepted, excluded, failed = [], [], []
    seen = set()
    for r in rows:
        ok, reason = technical_checks_ok(r)
        if ok and provenance_ok(r.get("source") or ""):
            key = ((r.get("audio_sha256") or ""), (r.get("text_hash") or ""))
            if key in seen:
                failed.append((r, "duplicate"))
                continue
            seen.add(key)
            accepted.append(r)
        else:
            failed.append((r, reason or "provenance_not_documented"))

    def with_acceptance(r: dict) -> dict:
        out = dict(r)
        out["transcription_status"] = ACCEPTED_STATUS
        out["source_trusted_at"] = ts_now
        out["source_trusted_source"] = r.get("source") or ""
        out["source_trusted_evidence"] = "original_public_dataset_provided_transcript"
        out["source_trusted_policy"] = ACCEPTANCE_POLICY
        return out

    accepted_rows = [with_acceptance(r) for r in accepted]
    excluded_rows = excluded
    failed_rows = failed

    fields = list(rows[0].keys()) + [
        "source_trusted_at",
        "source_trusted_source",
        "source_trusted_evidence",
        "source_trusted_policy",
    ]
    SOURCE_TRUSTED_DIR.mkdir(parents=True, exist_ok=True)
    with (SOURCE_TRUSTED_DIR / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in accepted_rows:
            w.writerow(r)

    def count_by_source(group):
        out = {}
        for r, _ in group:
            src = r.get("source") or "unknown"
            out[src] = out.get(src, 0) + 1
        return out

    duration_hours = sum(float(r.get("duration_seconds") or 0) for r in accepted_rows) / 3600
    stats = {
        "policy": ACCEPTANCE_POLICY,
        "accepted_status": ACCEPTED_STATUS,
        "accepted": len(accepted_rows),
        "excluded": len(excluded_rows),
        "failed": len(failed_rows),
        "accepted_by_source": count_by_source([(r, "") for r in accepted_rows]),
        "excluded_by_source": count_by_source(excluded_rows),
        "failed_by_source": count_by_source(failed_rows),
        "accepted_duration_hours": round(duration_hours, 4),
        "sources": list(SOURCE_TRUST_SOURCES),
        "timestamp_utc": ts_now,
    }
    (SOURCE_TRUSTED_DIR / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "policy": ACCEPTANCE_POLICY,
        "timestamp_utc": ts_now,
        "accepted_status": ACCEPTED_STATUS,
        "accepted": len(accepted_rows),
        "excluded": len(excluded_rows),
        "failed": len(failed_rows),
        "accepted_by_source": stats["accepted_by_source"],
        "excluded_by_source": stats["excluded_by_source"],
        "failed_by_source": stats["failed_by_source"],
        "accepted_sample_ids_sha256": hashlib.sha256(
            "\n".join(sorted(r.get("sample_id") or "" for r in accepted_rows)).encode("utf-8")
        ).hexdigest(),
        "notes": "Source-trusted acceptance is a transcription-source status. It does not constitute human verification and does not constitute legal clearance. Training authorization remains governed by rights status.",
    }
    (SOURCE_TRUSTED_DIR / "source_trust_acceptance_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "policy": ACCEPTANCE_POLICY,
        "pending_targets": len(rows),
        "accepted": len(accepted_rows),
        "excluded": len(excluded_rows),
        "failed": len(failed_rows),
        "accepted_duration_hours": round(duration_hours, 4),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
