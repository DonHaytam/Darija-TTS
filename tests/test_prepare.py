"""Unit tests for scripts/prepare.py. Uses synthetic audio only, so they run without the datasets."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import prepare as P  # noqa: E402

CFG = json.loads((ROOT / "configs" / "phase1.json").read_text(encoding="utf-8"))
Q = CFG["quality"]


def sine_wav_bytes(seconds=2.0, sr=44100, channels=2, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * 440 * t)
    data = np.stack([x] * channels, axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_to_mono_16k_downmixes_and_resamples():
    x, sr = P.load_audio(sine_wav_bytes(seconds=1.0, sr=44100, channels=2))
    mono = P.to_mono_16k(x, sr)
    assert x.shape[1] == 2 and sr == 44100
    assert mono.ndim == 1 and abs(len(mono) - 16000) <= 1


def test_to_pcm16_clips_out_of_range():
    pcm = P.to_pcm16(np.array([2.0, -2.0, 0.0]))
    assert pcm.dtype == np.dtype("<i2")
    assert pcm.tolist() == [32767, -32768, 0]


def test_clean_text_normalises_only_invisible_and_spacing():
    raw = "  ﻿مرحبا‎   بيك\x00 \n  "
    assert P.clean_text(raw) == "مرحبا بيك"
    assert P.clean_text(None) == ""


def test_check_text_rejects_empty_and_flags_numbers_only():
    assert P.check_text("") == (["empty_transcript"], [])
    assert P.check_text("123") == ([], ["no_letters"])
    assert P.check_text("nan") == (["placeholder_transcript"], [])
    assert P.check_text("شنو هادا") == ([], [])


def test_check_audio_rejects_short_and_silent_flags_nothing_for_speech():
    sil = np.zeros(16000 * 2, dtype=np.int16)
    short = P.to_pcm16(np.sin(np.linspace(0, 100, 1600)) * 0.5)
    speech = P.to_pcm16(np.sin(np.linspace(0, 500, 16000 * 2)) * 0.5)
    assert "silent" in P.check_audio(sil, Q)[0]
    assert "too_short" in P.check_audio(short, Q)[0]
    assert P.check_audio(speech, Q) == ([], [])


def test_process_item_writes_wav_and_rejects_duplicate(tmp_path):
    seen = {}
    src = CFG["sources"]["dvoice_darija_v1_1"]
    base = {"audio": sine_wav_bytes(), "text": "هادي تجربة", "speaker_id": "", "source": "dvoice_darija_v1_1",
            "group": "darija", "language": "ary", "dialect": "Moroccan Darija"}
    first = P.process_item({**base, "id": "a"}, src, Q, tmp_path, seen)
    second = P.process_item({**base, "id": "b"}, src, Q, tmp_path, seen)
    assert first["quality_status"] == "pass" and first["audio_path"] == "audio/darija/a.wav"
    assert second["quality_status"] == "rejected" and second["quality_notes"].startswith("duplicate_audio_of:a")
    info = sf.info(tmp_path / first["audio_path"])
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert not (tmp_path / "audio" / "darija" / "b.wav").exists()


def test_process_item_rejects_unreadable_audio(tmp_path):
    src = CFG["sources"]["dvoice_darija_v1_1"]
    item = {"audio": b"not audio", "text": "كلام", "speaker_id": "", "source": "x", "group": "darija",
            "language": "ary", "dialect": "Moroccan Darija", "id": "bad"}
    row = P.process_item(item, src, Q, tmp_path, {})
    assert row["quality_status"] == "rejected" and "unreadable_audio" in row["quality_notes"]


def _rows(speakers_sizes, unknown=0):
    rows = []
    for spk, n in speakers_sizes.items():
        rows += [{"speaker_id": spk, "quality_status": "pass", "split": ""} for _ in range(n)]
    rows += [{"speaker_id": "", "quality_status": "pass", "split": ""} for _ in range(unknown)]
    return rows


def test_assign_splits_is_speaker_independent_and_balanced():
    sizes = {f"spk{i:02d}": 10 + i for i in range(20)}
    rows = _rows(sizes, unknown=5)
    P.assign_splits(rows, {"train": 0.8, "validation": 0.1, "test": 0.1}, seed=13)
    owner = {}
    for r in rows:
        if r["speaker_id"]:
            assert owner.setdefault(r["speaker_id"], r["split"]) == r["split"]
    assert sum(r["split"] == "unassigned" for r in rows) == 5
    n = sum(1 for r in rows if r["speaker_id"])
    train = sum(1 for r in rows if r["split"] == "train")
    assert 0.7 < train / n < 0.9


def test_assign_splits_fails_loudly_with_too_few_speakers():
    rows = _rows({"a": 5, "b": 5})
    with pytest.raises(ValueError):
        P.assign_splits(rows, {"train": 0.8, "validation": 0.1, "test": 0.1}, seed=1)


def test_speaker_for_row_uses_inclusive_ranges():
    r = [[0, 999, "doda-F1"], [1000, 1999, "doda-M3"]]
    assert P.speaker_for_row(r, 0) == "doda-F1" and P.speaker_for_row(r, 999) == "doda-F1"
    assert P.speaker_for_row(r, 1000) == "doda-M3" and P.speaker_for_row(r, 2000) == ""


def test_doda_speaker_ranges_cover_all_12743_rows_without_gaps_or_overlap():
    ranges = sorted(CFG["sources"]["doda_audio"]["speaker_ranges"])
    assert ranges[0][0] == 0 and ranges[-1][1] == 12742
    assert all(b[0] == a[1] + 1 for a, b in zip(ranges, ranges[1:]))
