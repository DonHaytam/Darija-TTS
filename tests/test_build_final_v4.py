"""Tests for build_final_v4: normalisation, exclusion and text-level split (synthetic rows)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_final_v4 as B  # noqa: E402
import pytest


@pytest.fixture(autouse=True)
def _stand_in_vocab(monkeypatch):
    # stand-in for models/mms-tts-ara/vocab.json (untracked): Arabic letters and space only
    monkeypatch.setattr(B, "MODEL_VOCAB", set("ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءئؤإأآة "))


def row(i, text, status="pass"):
    return {"id": f"s-{i}", "audio_path": f"audio/s/{i}.wav", "text": text, "duration_s": "2.0", "source": "s",
            "quality_status": status, "quality_notes": "", "audio_sha256": f"h{i}", "split": ""}


def test_normalize_removes_tatweel_and_maps_compatibility_forms():
    assert B.normalize("سلـــام") == "سلام"  # elongation mark removed
    assert B.normalize("ﻻ  ۱۲") == B.normalize("لا  ۱۲")  # NFKC: presentation forms folded
    assert B.normalize("  a\u200bb  ") == "ab"  # zero-width space removed, whitespace collapsed


def test_empty_and_placeholder_transcripts_are_excluded():
    kept, excluded = B.build([row(1, "ـــ"), row(2, "nan"), row(3, "سلام")])
    assert [k["recording_id"] for k in kept] == ["s-3"]
    assert {e["recording_id"] for e in excluded} == {"s-1", "s-2"}


def test_identical_transcripts_share_one_split_and_flagged_rows_are_not_trained_on():
    rows = [row(i, "مرحبا بيكم") for i in range(50)] + [row(100, "شي حاجة", "flagged")]
    kept, _ = B.build(rows)
    same = {k["split"] for k in kept if k["text"] == "مرحبا بيكم"}
    assert len(same) == 1 and same <= {"train", "validation", "test"}
    assert [k["split"] for k in kept if k["recording_id"] == "s-100"] == ["review"]
    assert all(k["speaker_id"] == "" and k["speaker_status"] == "unknown" for k in kept)


def test_model_text_strips_turn_markers_diacritics_and_punctuation():
    assert B.model_text(">> مَرْحَبًا، بيكم!") == "مرحبا بيكم"
    assert B.mms_ok(B.model_text(">> مرحبا بيكم")) is True
    assert B.mms_ok(B.model_text("hello مرحبا")) is False  # Latin is outside the Arabic vocabulary


def test_diacritic_and_punctuation_variants_share_one_split():
    rows = [row(1, "مرحبا بيكم"), row(2, "مَرْحَبًا بيكم."), row(3, ">> مرحبا، بيكم")]
    kept, _ = B.build(rows)
    assert len({k["split"] for k in kept}) == 1
