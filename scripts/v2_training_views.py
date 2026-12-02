#!/usr/bin/env python
"""Vue metier: separation technique vs autorisation legale pour le TTS training.

Mission: decouple license gating from technical TTS training eligibility.

- Technical eligibility (data quality): audio approved, duration within policy,
  text_tts non-empty, identifiers valid, transcript present / not rejected.
- Rights status (legal): cleared / license_unresolved / license_conflict /
  consent_pending / restricted.

The two dimensions are kept independent; licensing lives ONLY in the
authorization gate, never in the technical eligibility filter.

Dataset views produced:
- outputs/tts_training_verified/      : existing legally cleared + technically eligible records.
- outputs/tts_technical_candidates/   : technically eligible records incl. unresolved rights (inspection / research only).
- outputs/tts_training_authorized/    : eligible for actual model training after technical + rights requirements.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "outputs/tts_v2/metadata.csv"
CANDIDATES = ROOT / "outputs/tts_technical_candidates"
AUTHORIZED = ROOT / "outputs/tts_training_authorized"
TRAINED = ROOT / "outputs/tts_training_verified"

TRAINABLE_TRANSCRIPT_STATUSES = ("verified", "accepted_v1", "accepted_revalidated", "source_verified")
PENDING_TRANSCRIPT_STATUSES = ("pending_review", "source_subtitle_unverified")
LICENSE_CONFLICT = "conflicting"
LICENSE_UNRESOLVED_STATUSES = {"", "unknown", "not_specified", "not_declared", "missing"}
CLEARED_CONSENT_STATUSES = {"not_applicable_public_dataset", "documented", "accepted_public"}
PENDING_CONSENT_STATUSES = {"pending_documented_consent", "unknown", "pending", "missing"}
MIN_DURATION_S = 0.55
MAX_DURATION_S = 15.05


def technical_ok(r: dict) -> bool:
    if (r.get("audio_status") or "").strip() != "approved":
        return False
    try:
        dur = float(r.get("duration_seconds") or 0)
    except (TypeError, ValueError):
        return False
    if not (MIN_DURATION_S <= dur <= MAX_DURATION_S):
        return False
    if not (r.get("text_tts") or "").strip():
        return False
    if not (r.get("sample_id") or "").strip():
        return False
    if not (r.get("audio_path") or "").strip():
        return False
    ts = (r.get("transcription_status") or "").strip()
    if ts in ("", "missing", "rejected"):
        return False
    return True


def transcript_trainable(r: dict) -> bool:
    ts = (r.get("transcription_status") or "").strip()
    return ts in TRAINABLE_TRANSCRIPT_STATUSES


def transcript_pending(r: dict) -> bool:
    ts = (r.get("transcription_status") or "").strip()
    return ts in PENDING_TRANSCRIPT_STATUSES


def rights_of(r: dict) -> dict:
    lic = (r.get("license_status") or "").strip()
    lic_unres = lic in LICENSE_UNRESOLVED_STATUSES
    lic_conf = lic == LICENSE_CONFLICT
    consent = (r.get("consent_status") or "").strip()
    consent_pend = consent in PENDING_CONSENT_STATUSES
    cleared = (
        (not lic_unres)
        and (not lic_conf)
        and (not consent_pend)
        and consent in CLEARED_CONSENT_STATUSES
    )
    return {
        "cleared": cleared,
        "license_unresolved": lic_unres,
        "license_conflict": lic_conf,
        "consent_pending": consent_pend,
        "restricted": False,
        "license_status": lic,
        "consent_status": consent,
    }


def classify(r: dict):
    tech = technical_ok(r)
    tr = transcript_trainable(r) or transcript_pending(r)
    rights = rights_of(r)
    return tech, tr, rights


def main() -> int:
    rows = []
    with META.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tech, tr, rights = classify(r)
            rows.append((r, tech, tr, rights))

    authorized = [
        t for t in rows
        if t[1] and transcript_trainable(t[0]) and t[3]["cleared"]
    ]
    candidates = [t for t in rows if t[1] and not t[3]["cleared"] and (t[3]["license_unresolved"] or t[3]["license_conflict"] or t[3]["consent_pending"])]

    def sources_of(group):
        out = {}
        for r, tech, tr, rights in group:
            src = r.get("source") or "unknown"
            out[src] = out.get(src, 0) + 1
        return out

    duration_hours = sum(float(r.get("duration_seconds") or 0) for r, *_ in authorized) / 3600

    # ---- technical candidates view ----
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0][0].keys())
    with (CANDIDATES / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r, tech, tr, rights in candidates:
            w.writerow(r)
    cand_stats = {
        "total_technical_candidates": len(candidates),
        "sources": sources_of(candidates),
        "rights_breakdown": {
            "license_conflict": sum(1 for t in candidates if t[3]["license_conflict"]),
            "license_unresolved": sum(1 for t in candidates if t[3]["license_unresolved"]),
            "consent_pending": sum(1 for t in candidates if t[3]["consent_pending"]),
        },
        "notes": "Inspection / research only. Technical candidates must never be used for training without confirmed legal authorization.",
    }
    (CANDIDATES / "statistics.json").write_text(json.dumps(cand_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- authorized training view ----
    import shutil as _sh
    audio_dir = AUTHORIZED / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for r, tech, tr, rights in authorized:
        src = ROOT / (r.get("audio_path") or "")
        dst = audio_dir / ((r.get("sample_id") or "audio") + ".wav")
        if src.is_file() and not dst.exists():
            _sh.copy2(src, dst)
    with (AUTHORIZED / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r, tech, tr, rights in authorized:
            w.writerow(r)
    auth_stats = {
        "total_authorized": len(authorized),
        "total_duration_hours": round(duration_hours, 4),
        "sources": sources_of(authorized),
        "criteria": [
            "technical_eligibility",
            "transcript_verified",
            "rights_cleared",
        ],
        "note": "Records eligible for actual TTS model training after technical and legal requirements were satisfied.",
    }
    (AUTHORIZED / "statistics.json").write_text(json.dumps(auth_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    authorized_sources = {}
    for r, tech, tr, rights in authorized:
        src = r.get("source") or "unknown"
        authorized_sources[src] = authorized_sources.get(src, 0) + 1

    result = {
        "release_universe_rows": len(rows),
        "technical_candidates": len(candidates),
        "authorized_training": len(authorized),
        "cleared_technically_eligible": sum(1 for t in rows if t[1] and t[3]["cleared"]),
        "candidates_sources": sources_of(candidates),
        "authorized_sources": authorized_sources,
        "candidates_rights_breakdown": cand_stats["rights_breakdown"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
