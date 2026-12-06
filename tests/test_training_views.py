"""Tests de la separation technique vs autorisation legale (mission TTS training blockers)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v2_training_data import (  # noqa: E402
    TrainingAuthorizationError,
    check_training_record,
    load_training_dataset,
)
from v2_training_views import (  # noqa: E402
    CANDIDATES,
    TRAINED,
    classify,
    technical_ok,
)

AUTHORIZED_DIR = ROOT / "outputs/tts_training_authorized"
AUTHORIZED_META = AUTHORIZED_DIR / "metadata.csv"
CANDIDATES_META = CANDIDATES / "metadata.csv"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


def test_technical_eligibility_is_independent_of_licensing():
    row = {
        "audio_status": "approved",
        "duration_seconds": "5.0",
        "text_tts": "مرحبا",
        "sample_id": "synthetic_candidate_1",
        "audio_path": "data/raw/public_datasets/doda_audio/x.wav",
        "transcription_status": "source_subtitle_unverified",
    }
    tech, tr, rights = classify(row)
    assert tech is True, "un enregistrement en attente doit rester techniquement eligible"
    assert tr is True, "pending_review / source_subtitle_unverified doit etre techniquement processable"
    assert rights["cleared"] is False, "licence absente -> droits non clears -> candidat technique"
    assert technical_ok(row) is True


@pytest.mark.data
def test_unresolved_license_records_appear_in_technical_candidates():
    rows, _ = read_csv(CANDIDATES_META)
    ananssabdaghi = [r for r in rows if r.get("source") == "anassdabaghi_tts_darija"]
    kandir = [r for r in rows if r.get("source") == "kandir_darija_tts_clean"]
    assert len(ananssabdaghi) > 0, "les enregistrements conflictuels doivent etre dans les candidats techniques"
    assert len(kandir) > 0, "les enregistrements sans licence doivent etre dans les candidats techniques"
    assert all((r.get("license_status") or "") == "conflicting" for r in ananssabdaghi)
    assert all((r.get("license_status") or "") == "not_specified" for r in kandir)


@pytest.mark.data
def test_unresolved_license_records_cannot_enter_authorized_training():
    rows, _ = read_csv(AUTHORIZED_META)
    bad = [r["sample_id"] for r in rows if (r.get("license_status") or "") in ("conflicting", "not_specified")]
    assert bad == [], f"enregistrements sans licence valide ne doivent pas entrer dans le training autorise: {bad[:5]}"
    allowed_sources = {"doda_audio", "dvoice_darija"}
    bad_sources = [r["source"] for r in rows if r.get("source") not in allowed_sources]
    assert bad_sources == [], f"sources non autorisees dans le training autorise: {bad_sources[:5]}"
    stats = json.loads((AUTHORIZED_DIR / "statistics.json").read_text(encoding="utf-8"))
    assert stats["total_authorized"] > 0


def test_training_loader_rejects_technical_candidates():
    with pytest.raises(TrainingAuthorizationError):
        load_training_dataset(base_dir=CANDIDATES)


@pytest.mark.data
def test_training_loader_accepts_authorized_set():
    rows, manifest = load_training_dataset()
    assert len(rows) > 0
    assert manifest["safety"]["technical_candidates_allowed"] is False
    assert manifest["safety"]["unresolved_license_records_included"] is False


def test_training_loader_rejects_unauthorized_record():
    row = {
        "sample_id": "anassdabaghi_tts_darija_000000",
        "source": "anassdabaghi_tts_darija",
        "transcription_status": "source_subtitle_unverified",
        "license_status": "conflicting",
        "consent_status": "not_applicable_public_dataset",
        "audio_status": "approved",
        "text_tts": "مرحبا",
        "duration_seconds": "5.0",
    }
    problems = check_training_record(row)
    assert problems, "un enregistrement non autorise doit etre detecte"
    assert any("rights_not_cleared" in p or "transcript_not_verified" in p for p in problems)


@pytest.mark.data
def test_existing_authorized_and_verified_sets_are_consistent():
    auth_rows, _ = read_csv(AUTHORIZED_META)
    verified_rows, _ = read_csv(TRAINED / "metadata.csv")
    auth_ids = {r["sample_id"] for r in auth_rows}
    verified_ids = {r["sample_id"] for r in verified_rows}
    assert auth_ids == verified_ids, "le training autorise doit correspondre au set humanement verifie cleared"
    assert len(auth_rows) == 5308
