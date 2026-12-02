"""Tests du contrôle qualité audio et de l'alignement texte/audio."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.align.checks import align_sample, duration_check, find_differences  # noqa: E402
from darija_tts.audio.quality import analyze_array  # noqa: E402

TH = {
    "min_duration": 0.6,
    "max_duration": 20.0,
    "min_rms_dbfs": -34.0,
    "max_rms_dbfs": -8.0,
    "max_clipping_ratio": 0.005,
    "max_silence_ratio": 0.45,
    "min_snr_db": 12.0,
    "max_dc_offset": 0.02,
}


def _tone(dur=2.0, sr=22050, freq=150.0, amp=0.4):
    t = np.arange(int(dur * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_clean_audio_passes_quality():
    q = analyze_array(_tone(), 22050, 1, TH)
    assert q.label in ("excellent", "good")
    assert "clipping" not in q.flags


def test_clipping_is_detected():
    x = np.ones(22050, dtype=np.float32) * 1.2
    q = analyze_array(x, 22050, 1, TH)
    assert "clipping" in q.flags
    assert q.worst_severity in ("error", "block")


def test_silence_is_detected():
    x = np.zeros(22050, dtype=np.float32)
    x[5000:9000] = _tone(4000 / 22050)
    q = analyze_array(x, 22050, 1, TH)
    assert "excessive_silence" in q.flags


def test_low_snr_is_detected():
    rng = np.random.default_rng(0)
    tone = _tone(2.0, amp=0.05)
    x = tone + rng.normal(0, 0.08, tone.size).astype(np.float32)
    q = analyze_array(x, 22050, 1, TH)
    assert "low_snr" in q.flags


def test_too_short_audio_is_blocked():
    q = analyze_array(_tone(0.2), 22050, 1, TH)
    assert "too_short" in q.flags


def test_duration_check_flags_mismatch():
    res = duration_check("جملة طويلة بزاف ديال الكلام", 0.5, {})
    assert not res["ok"]
    assert res["flag"] == "duration_outlier"


def test_duration_check_accepts_plausible():
    res = duration_check("جملة قصيرة", 2.0, {})
    assert res["ok"]


def test_find_differences_reports_missing_and_extra():
    d = find_differences("شنو كاير اليوم", "شنو كاير أمس")
    assert d["missing"]
    assert d["jaccard"] < 1.0


def test_align_sample_flags_mismatch():
    res = align_sample("شنو كاير اليوم؟", 2.0, "غادي نتلاقاو ف الساحة ديال النخيل",
                       {"asr_roundtrip_min_jaccard": 0.6})
    assert "transcription_mismatch" in res.flags
    assert res.align_score < 0.8
    assert res.needs_review


def test_align_sample_without_asr_is_neutral():
    res = align_sample("شنو كاير اليوم؟", 2.5, "", {})
    assert "transcription_mismatch" not in res.flags


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
