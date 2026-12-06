"""Tests du pool de candidats techniques TTS training (mission: all technically accepted sources)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(ROOT / "scripts")
import sys
sys.path.insert(0, sys_path)

from v2_training_candidates import (  # noqa: E402
    select,
    source_trust_status,
    legal_status,
    technical_status,
    training_eligibility,
    validate_candidate_row,
)

CANDIDATES_DIR = ROOT / "outputs/tts_training_candidates"
CANDIDATES_META = CANDIDATES_DIR / "metadata.csv"
SPLIT_DIR = ROOT / "outputs/splits_training_candidates"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


@pytest.mark.data
def test_candidate_pool_final_count_is_43722():
    rows, _ = read_csv(CANDIDATES_META)
    stats = json.loads((CANDIDATES_DIR / "statistics.json").read_text(encoding="utf-8"))
    assert len(rows) == 43722
    assert stats["final_technical_candidate_count"] == 43722
    assert stats["total_accepted"] == 43722
    assert stats["total_rejected"] == 0
    assert stats["total_duplicates_removed"] == 0
    assert stats["final_duration_hours"] == 35.0254


@pytest.mark.data
def test_conflict_and_unresolved_can_enter_candidate_pool():
    rows, _ = read_csv(CANDIDATES_META)
    by_source = {}
    for r in rows:
        src = r.get("source") or ""
        by_source.setdefault(src, []).append(r)
    ananssabdaghi = by_source["anassdabaghi_tts_darija"]
    kandir = by_source["kandir_darija_tts_clean"]
    assert len(ananssabdaghi) == 22781
    assert len(kandir) == 15633
    a = ananssabdaghi[0]
    k = kandir[0]
    assert a["technical_status"] == "accepted"
    assert a["source_trust_status"] == "source_trusted"
    assert a["legal_status"] == "conflict"
    assert a["training_eligibility"] == "eligible"
    assert k["technical_status"] == "accepted"
    assert k["source_trust_status"] == "source_trusted"
    assert k["legal_status"] == "unresolved"
    assert k["training_eligibility"] == "eligible"


def test_invalid_record_rejected_regardless_of_legal_status():
    bad = {
        "sample_id": "synthetic_invalid_1",
        "source": "anassdabaghi_tts_darija",
        "transcription_status": "source_trusted",
        "license_status": "conflicting",
        "consent_status": "not_applicable_public_dataset",
        "audio_status": "missing",
        "duration_seconds": "5.0",
        "text_tts": "مرحبا",
        "text_original": "مرحبا",
        "audio_path": "data/raw/public_datasets/ananssabdaghi_tts_darija/x.wav",
    }
    ok, reason = validate_candidate_row(bad)
    assert ok is False
    assert reason == "audio_not_approved"
    assert technical_status(bad) == "rejected"
    assert training_eligibility(bad) == "ineligible"
    pool_rows = [bad]
    assert select("all_technically_accepted", pool_rows) == []
    assert select("authorized_only", pool_rows) == []


@pytest.mark.data
def test_original_legal_metadata_unchanged():
    st_rows, _ = read_csv(ROOT / "outputs/tts_source_trusted/metadata.csv")
    auth_rows, _ = read_csv(ROOT / "outputs/tts_training_authorized/metadata.csv")
    cand_rows, _ = read_csv(CANDIDATES_META)
    st_by_id = {r["sample_id"]: r for r in st_rows}
    auth_by_id = {r["sample_id"]: r for r in auth_rows}
    for r in cand_rows:
        if r["source"] in ("anassdabaghi_tts_darija", "kandir_darija_tts_clean"):
            orig = st_by_id.get(r["sample_id"])
            assert orig is not None
            assert (r.get("license_status") or "") == (orig.get("license_status") or "")
            assert (r.get("consent_status") or "") == (orig.get("consent_status") or "")
            assert (r.get("license") or "") == (orig.get("license") or "")
        elif r["source"] in ("doda_audio", "dvoice_darija"):
            orig = auth_by_id.get(r["sample_id"])
            assert orig is not None
            assert (r.get("license_status") or "") == (orig.get("license_status") or "")
            assert (r.get("consent_status") or "") == (orig.get("consent_status") or "")


@pytest.mark.data
def test_authorized_only_mode_selects_5308():
    rows, _ = read_csv(CANDIDATES_META)
    auth_only = select("authorized_only", rows)
    all_tech = select("all_technically_accepted", rows)
    assert len(auth_only) == 5308
    assert len(all_tech) == 43722
    assert all((r.get("legal_status") or "") == "authorized" for r in auth_only)
    assert all((r.get("technical_status") or "") == "accepted" for r in all_tech)


def test_no_split_leakage_across_candidate_splits():
    stats = json.loads((SPLIT_DIR / "split_statistics.json").read_text(encoding="utf-8"))
    assert stats["strategy"] == "deterministic_shuffle_from_technical_candidates"
    assert stats["random_seed"] == 42
    assert sum(stats["splits"].values()) == stats["total_eligible"] == 43722
    seen = {}
    counts = {}
    for split in ("train", "validation", "test"):
        part, _ = read_csv(SPLIT_DIR / f"{split}.csv")
        for r in part:
            sid = r["sample_id"]
            assert sid not in seen, f"overlap split {split}"
            seen[sid] = split
            counts[split] = counts.get(split, 0) + 1
    assert len(seen) == 43722
