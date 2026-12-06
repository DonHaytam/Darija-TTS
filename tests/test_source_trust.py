"""Tests de l'acceptance bulk source-trusted (mission: Trust Public Darija TTS Sources)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE_TRUSTED_DIR = ROOT / "outputs/tts_source_trusted"
SOURCE_TRUSTED_META = SOURCE_TRUSTED_DIR / "metadata.csv"
AUTHORIZED_DIR = ROOT / "outputs/tts_training_authorized"
AUTHORIZED_META = AUTHORIZED_DIR / "metadata.csv"
V2_META = ROOT / "outputs/tts_v2/metadata.csv"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


@pytest.mark.data
def test_source_trusted_acceptance_counts():
    rows, _ = read_csv(SOURCE_TRUSTED_META)
    stats = json.loads((SOURCE_TRUSTED_DIR / "statistics.json").read_text(encoding="utf-8"))
    assert stats["accepted"] == len(rows)
    assert len(rows) == 38414, f"attendu 38414 enregistrements source-trusted, obtenu {len(rows)}"
    assert stats["accepted"] == 38414
    assert stats["failed"] == 0
    assert stats["excluded"] == 0
    assert stats["accepted_by_source"]["anassdabaghi_tts_darija"] == 22781
    assert stats["accepted_by_source"]["kandir_darija_tts_clean"] == 15633
    assert stats["accepted_status"] == "source_trusted"
    assert stats["policy"] == "source_trusted_bulk_acceptance_v1"


@pytest.mark.data
def test_source_trusted_not_authorized_for_training():
    auth_rows, _ = read_csv(AUTHORIZED_META)
    auth_ids = {r["sample_id"] for r in auth_rows}
    st_rows, _ = read_csv(SOURCE_TRUSTED_META)
    st_ids = {r["sample_id"] for r in st_rows}
    assert st_ids.isdisjoint(auth_ids), "les enregistrements source-trusted ne doivent pas entrer dans le training autorise"


@pytest.mark.data
def test_source_trusted_preserves_original_transcript_and_audio():
    v2_rows, _ = read_csv(V2_META)
    v2_by_id = {r["sample_id"]: r for r in v2_rows}
    st_rows, _ = read_csv(SOURCE_TRUSTED_META)
    for r in st_rows:
        orig = v2_by_id.get(r["sample_id"])
        assert orig is not None, f"sources manquantes dans la release: {r['sample_id']}"
        assert (r.get("text_tts") or "") == (orig.get("text_tts") or ""), r["sample_id"]
        assert (r.get("text_original") or "") == (orig.get("text_original") or ""), r["sample_id"]
        assert (r.get("audio_sha256") or "") == (orig.get("audio_sha256") or ""), r["sample_id"]


def test_source_trusted_technical_checks_reject_bad_rows():
    from v2_source_trust import ACCEPTANCE_POLICY, SOURCE_TRUST_SOURCES, technical_checks_ok, provenance_ok

    bad = {
        "audio_status": "missing",
        "duration_seconds": "99.0",
        "text_tts": "",
        "text_original": "x",
        "audio_path": "data/raw/x.wav",
    }
    ok, reason = technical_checks_ok(bad)
    assert ok is False
    assert reason == "audio_not_approved"

    ok, reason = technical_checks_ok({
        "audio_status": "approved",
        "duration_seconds": "5.0",
        "text_tts": "مرحبا",
        "text_original": "مرحبا",
        "audio_path": "data/raw/x.wav",
    })
    assert ok is True
    assert reason == "ok"
    assert provenance_ok("anassdabaghi_tts_darija") is True
    assert provenance_ok("not_a_source") is False
    assert SOURCE_TRUST_SOURCES == ("anassdabaghi_tts_darija", "kandir_darija_tts_clean")
    assert ACCEPTANCE_POLICY == "source_trusted_bulk_acceptance_v1"
