#!/usr/bin/env python
"""Training candidate pool: all technically accepted Darija TTS sources.

Mission: enable Darija TTS training with all technically accepted sources.

- Builds the combined technical training candidate pool from:
  - `outputs/tts_source_trusted/` (source-trusted bulk-accepted: ananssabdaghi + kandir)
  - `outputs/tts_training_authorized/` (legally cleared + verified: doda + dvoice)
- Per record it exposes (independently):
  - technical_status: accepted / rejected
  - source_trust_status: source_trusted / unverified
  - legal_status: authorized / conflict / unresolved / unknown
  - training_eligibility: eligible / ineligible
- Legal metadata is never rewritten or falsified; legal_status is derived read-only.
- Training selection modes:
  - authorized_only        -> legal_status == authorized
  - all_technically_accepted -> technical_status == accepted
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TRUSTED_DIR = ROOT / "outputs/tts_source_trusted"
AUTHORIZED_DIR = ROOT / "outputs/tts_training_authorized"
CANDIDATES_DIR = ROOT / "outputs/tts_training_candidates"
SPLIT_DIR = ROOT / "outputs/splits_training_candidates"

SOURCE_TRUSTED_SOURCES = ("anassdabaghi_tts_darija", "kandir_darija_tts_clean")
HUMAN_VERIFIED_SOURCES = ("doda_audio", "dvoice_darija")
ACCEPTED_STATUS = "accepted"
ELIGIBLE_STATUS = "eligible"
TRAINABLE_TRANSCRIPT_STATUSES = ("verified", "accepted_v1", "accepted_revalidated", "source_verified")
PENDING_TRANSCRIPT_STATUSES = ("pending_review", "source_subtitle_unverified")
MIN_DURATION_S = 0.55
MAX_DURATION_S = 15.05
LICENSE_CONFLICT = "conflicting"
LICENSE_UNRESOLVED_STATUSES = {"", "unknown", "not_specified", "not_declared", "missing"}
CLEARED_CONSENT_STATUSES = {"not_applicable_public_dataset", "documented", "accepted_public"}
PENDING_CONSENT_STATUSES = {"pending_documented_consent", "unknown", "pending", "missing"}


def load_view_metadata(directory: Path):
    p = directory / "metadata.csv"
    rows = []
    with p.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def source_trust_status(r: dict) -> str:
    ts = (r.get("transcription_status") or "").strip()
    if ts in ("source_trusted",) or ts in TRAINABLE_TRANSCRIPT_STATUSES:
        return "source_trusted"
    if ts in PENDING_TRANSCRIPT_STATUSES:
        return "unverified"
    return "unverified"


def legal_status(r: dict) -> str:
    lic = (r.get("license_status") or "").strip()
    lic_unres = lic in LICENSE_UNRESOLVED_STATUSES
    lic_conf = lic == LICENSE_CONFLICT
    consent = (r.get("consent_status") or "").strip()
    consent_pend = consent in PENDING_CONSENT_STATUSES
    cleared = (not lic_unres) and (not lic_conf) and (not consent_pend) and consent in CLEARED_CONSENT_STATUSES
    if cleared:
        return "authorized"
    if lic_conf:
        return "conflict"
    if lic_unres:
        return "unresolved"
    if consent_pend:
        return "unresolved"
    return "unknown"


def technical_status(r: dict) -> str:
    ok, _ = validate_candidate_row(r)
    return ACCEPTED_STATUS if ok else "rejected"


def validate_candidate_row(r: dict):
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
    if (r.get("source") or "") not in SOURCE_TRUSTED_SOURCES + HUMAN_VERIFIED_SOURCES:
        return False, "source_unknown"
    return True, "ok"


def training_eligibility(r: dict) -> str:
    ok, _ = validate_candidate_row(r)
    if not ok:
        return "ineligible"
    return ELIGIBLE_STATUS


def build_pool():
    st_rows = load_view_metadata(SOURCE_TRUSTED_DIR)
    auth_rows = load_view_metadata(AUTHORIZED_DIR)
    by_id = {}
    for r in st_rows + auth_rows:
        sid = (r.get("sample_id") or "").strip()
        if not sid:
            continue
        if sid in by_id:
            raise ValueError(f"duplicate sample_id across candidate sources: {sid}")
        by_id[sid] = r
    return list(by_id.values())


def main() -> int:
    pool = build_pool()
    accepted, rejected = [], []
    for r in pool:
        ok, reason = validate_candidate_row(r)
        if ok:
            accepted.append(r)
        else:
            rejected.append((r, reason))

    seen = set()
    deduped = []
    dup_rejected = []
    for r in accepted:
        key = ((r.get("audio_sha256") or ""), (r.get("text_hash") or ""))
        if key in seen:
            dup_rejected.append(r)
            continue
        seen.add(key)
        deduped.append(r)

    fields = []
    for r in deduped + rejected + dup_rejected:
        for k in r:
            if k not in fields:
                fields.append(k)
    new_fields = ["technical_status", "source_trust_status", "legal_status", "training_eligibility"]
    for f in new_fields:
        if f not in fields:
            fields.append(f)

    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    with (CANDIDATES_DIR / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in deduped:
            out = dict(r)
            out["technical_status"] = technical_status(r)
            out["source_trust_status"] = source_trust_status(r)
            out["legal_status"] = legal_status(r)
            out["training_eligibility"] = training_eligibility(r)
            w.writerow({k: out.get(k, "") for k in fields})

    duration_hours = sum(float(r.get("duration_seconds") or 0) for r in deduped) / 3600
    by_source = {}
    by_legal = {}
    by_trust = {}
    by_tech = {}
    for r in deduped:
        src = r.get("source") or "unknown"
        by_source[src] = by_source.get(src, 0) + 1
        by_legal[legal_status(r)] = by_legal.get(legal_status(r), 0) + 1
        by_trust[source_trust_status(r)] = by_trust.get(source_trust_status(r), 0) + 1
        by_tech[technical_status(r)] = by_tech.get(technical_status(r), 0) + 1

    stats = {
        "total_candidate_pool_before_dedup": len(pool),
        "total_accepted": len(deduped),
        "total_rejected": len(rejected),
        "total_duplicates_removed": len(dup_rejected),
        "final_technical_candidate_count": len(deduped),
        "final_duration_hours": round(duration_hours, 4),
        "sources": by_source,
        "legal_status_breakdown": by_legal,
        "source_trust_status_breakdown": by_trust,
        "technical_status_breakdown": by_tech,
        "criteria": [
            "audio_status_approved",
            "duration_in_range",
            "text_nonempty",
            "source_known",
        ],
    }
    (CANDIDATES_DIR / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "technical_candidate_pool": {
            "total_before_dedup": len(pool),
            "accepted": len(deduped),
            "rejected": len(rejected),
            "duplicates_removed": len(dup_rejected),
            "final_count": len(deduped),
        },
        "duration_hours": round(duration_hours, 4),
        "sources": by_source,
        "legal_status_breakdown": by_legal,
        "source_trust_status_breakdown": by_trust,
        "technical_status_breakdown": by_tech,
        "exclusions": [
            {"sample_id": (r.get("sample_id") or ""), "reason": reason} for r, reason in rejected
        ] + [
            {"sample_id": (r.get("sample_id") or ""), "reason": "duplicate"} for r in dup_rejected
        ],
    }
    (CANDIDATES_DIR / "training_candidates_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # splits from accepted candidates (deterministic)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    ids = [r.get("sample_id") or "" for r in deduped]
    import random as _random
    rng = _random.Random(42)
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
    split_fields = ["sample_id", "speaker_id", "speaker_group", "source", "duration_seconds", "audio_path", "text_original", "audio_sha256", "text_hash", "validation_status"]
    for split, part in assigned.items():
        with (SPLIT_DIR / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=split_fields)
            w.writeheader()
            by_id2 = {r.get("sample_id") or "": r for r in deduped}
            for sid in part:
                r = by_id2.get(sid, {})
                w.writerow({k2: r.get(k2, "") for k2 in split_fields})
    split_stats = {
        "strategy": "deterministic_shuffle_from_technical_candidates",
        "random_seed": 42,
        "source_of_splits": "outputs/tts_training_candidates/metadata.csv",
        "splits": {s: len(v) for s, v in assigned.items()},
        "total_eligible": n,
    }
    (SPLIT_DIR / "split_statistics.json").write_text(json.dumps(split_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    result = {
        "final_technical_candidate_count": len(deduped),
        "total_before_dedup": len(pool),
        "total_accepted": len(deduped),
        "total_rejected": len(rejected),
        "total_duplicates_removed": len(dup_rejected),
        "duration_hours": round(duration_hours, 4),
        "sources": by_source,
        "legal_status_breakdown": by_legal,
        "source_trust_status_breakdown": by_trust,
        "training_modes": ["authorized_only", "all_technically_accepted"],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def select(mode: str, rows):
    if mode == "all_technically_accepted":
        return [r for r in rows if (r.get("technical_status") or "") == ACCEPTED_STATUS]
    if mode == "authorized_only":
        return [r for r in rows if (r.get("legal_status") or "") == "authorized"]
    raise ValueError(f"mode inconnu: {mode}")


def run_selection(mode: str, out: Path) -> list:
    pool = build_pool()
    accepted = []
    rejected = []
    for r in pool:
        ok, reason = validate_candidate_row(r)
        if not ok:
            rejected.append((r, reason))
            continue
        accepted.append(dict(r))
    dedup = []
    seen_dedup = set()
    dup_rejected = []
    for r in accepted:
        key = ((r.get("audio_sha256") or ""), (r.get("text_hash") or ""))
        if key in seen_dedup:
            dup_rejected.append(r)
            continue
        seen_dedup.add(key)
        dedup.append(r)
    if mode == "authorized_only":
        rows = [r for r in dedup if legal_status(r) == "authorized"]
    elif mode == "all_technically_accepted":
        rows = dedup
    else:
        raise ValueError(f"mode inconnu: {mode}")
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    new_fields = ["technical_status", "source_trust_status", "legal_status", "training_eligibility"]
    for f in new_fields:
        if f not in fields:
            fields.append(f)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            enriched = dict(r)
            enriched["technical_status"] = technical_status(r)
            enriched["source_trust_status"] = source_trust_status(r)
            enriched["legal_status"] = legal_status(r)
            enriched["training_eligibility"] = training_eligibility(r)
            w.writerow({k: enriched.get(k, "") for k in fields})
    stats = {
        "mode": mode,
        "total_selected": len(rows),
        "final_duration_hours": round(sum(float(r.get("duration_seconds") or 0) for r in rows) / 3600, 4),
        "sources": {},
    }
    by_source_sel = {}
    by_legal_sel = {}
    by_trust_sel = {}
    for r in rows:
        src = r.get("source") or "unknown"
        by_source_sel[src] = by_source_sel.get(src, 0) + 1
        by_legal_sel[legal_status(r)] = by_legal_sel.get(legal_status(r), 0) + 1
        by_trust_sel[source_trust_status(r)] = by_trust_sel.get(source_trust_status(r), 0) + 1
    stats["sources"] = by_source_sel
    if mode == "all_technically_accepted":
        stats = {
            "total_candidate_pool_before_dedup": len(pool),
            "total_accepted": len(dedup),
            "total_rejected": len(rejected),
            "total_duplicates_removed": len(dup_rejected),
            "final_technical_candidate_count": len(dedup),
            "final_duration_hours": round(sum(float(r.get("duration_seconds") or 0) for r in dedup) / 3600, 4),
            "sources": by_source_sel,
            "legal_status_breakdown": by_legal_sel,
            "source_trust_status_breakdown": by_trust_sel,
            "technical_status_breakdown": {"accepted": len(dedup)},
            "criteria": ["audio_status_approved", "duration_in_range", "text_nonempty", "source_known"],
        }
    (out / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    import argparse
    import json as _json
    ap = argparse.ArgumentParser(description="Training candidate pool / explicit selection")
    ap.add_argument("--mode", choices=["all_technically_accepted", "authorized_only"], default="all_technically_accepted")
    ap.add_argument("--out", default=str(CANDIDATES_DIR))
    args = ap.parse_args()
    rows = run_selection(args.mode, Path(args.out))
    print(_json.dumps({
        "mode": args.mode,
        "selected": len(rows),
        "out": str(args.out),
    }, ensure_ascii=False, indent=2))
