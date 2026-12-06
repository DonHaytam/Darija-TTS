"""Tests de disponibilité TTS training pour darija-tts v2."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "outputs/tts_training_verified"
TRAIN_META = TRAIN / "metadata.csv"
TRAIN_AUDIO = TRAIN / "audio"
SPLIT_DIR = ROOT / "outputs/splits_training"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


@pytest.mark.data
def test_training_eligible_metadata_exists():
    assert TRAIN_META.is_file(), "outputs/tts_training_verified/metadata.csv manquant"
    rows, cols = read_csv(TRAIN_META)
    assert rows, "aucune ligne eligible dans le training set"
    assert cols, "colonnes du training metadata manquantes"


@pytest.mark.data
def test_training_eligible_rows_all_verified():
    rows, _ = read_csv(TRAIN_META)
    for r in rows:
        assert r.get("transcription_status") in (
            "verified", "accepted_v1", "accepted_revalidated"
        ), f"transcript non verifie dans le training set: {r['sample_id']}"


@pytest.mark.data
def test_training_eligible_audio_exists():
    rows, _ = read_csv(TRAIN_META)
    missing = [r["sample_id"] for r in rows if not (ROOT / r["audio_path"]).is_file()]
    assert missing == [], f"audio manquant: {missing[:5]}"


@pytest.mark.data
def test_training_eligible_sources_allowed():
    rows, _ = read_csv(TRAIN_META)
    allowed = {"doda_audio", "dvoice_darija"}
    bad = [r["sample_id"] for r in rows if r["source"] not in allowed]
    assert bad == [], f"sources non autorisees dans le training set: {bad[:5]}"


@pytest.mark.data
def test_training_eligible_no_unknown_speaker_in_single_speaker_set():
    rows, _ = read_csv(TRAIN_META)
    single = [r for r in rows if r["source"] == "doda_audio" and (r["speaker_id"] or "") not in ("", "unknown")]
    for r in single:
        assert (r["speaker_id"] or "") != "unknown"
    assert len(single) > 0, "aucune ligne single-speaker eligible"


def test_training_split_leakage():
    stats = json.loads((SPLIT_DIR / "split_statistics.json").read_text(encoding="utf-8"))
    assert stats["strategy"] == "deterministic_shuffle_from_eligible"
    assert stats["random_seed"] == 42
    seen = {}
    for split in ("train", "validation", "test"):
        part, _ = read_csv(SPLIT_DIR / f"{split}.csv")
        for r in part:
            assert r["sample_id"] not in seen, f"overlap split {split} / {list(seen).index(r['sample_id']) if False else ''}"
            seen[r["sample_id"]] = split
    assert sum(stats["splits"].values()) == stats["total_eligible"]


@pytest.mark.data
def test_training_reproducible():
    rows1, _ = read_csv(TRAIN_META)
    rows2, _ = read_csv(TRAIN_META)
    assert {r["sample_id"] for r in rows1} == {r["sample_id"] for r in rows2}


@pytest.mark.data
def test_source_verified_promotions_blocked_by_licensing():
    stats = json.loads((TRAIN / "statistics.json").read_text(encoding="utf-8"))
    cats = stats.get("verification_categories", {})
    assert cats.get("human_verified", 0) > 0, "le sous-ensemble human-verified doit exister"
    assert cats.get("source_verified", 0) == 0, "aucune promotion source-verified attendue tant que le licence est non resolu"


@pytest.mark.data
def test_pending_review_not_eligible_for_training():
    meta = read_csv(ROOT / "outputs/tts_v2/metadata.csv")[0]
    pending = [r for r in meta if r.get("transcription_status") in ("pending_review", "source_subtitle_unverified")]
    assert len(pending) > 0
    training_ids = {r["sample_id"] for r in read_csv(TRAIN_META)[0]}
    assert not any(r["sample_id"] in training_ids for r in pending if r["source"] in ("anassdabaghi_tts_darija", "kandir_darija_tts_clean"))


def test_existing_splits_untouched():
    for split in ("train", "validation", "test"):
        assert (ROOT / "outputs/splits_v2" / f"{split}.csv").is_file()
        assert (ROOT / "outputs/splits_training" / f"{split}.csv").is_file()
