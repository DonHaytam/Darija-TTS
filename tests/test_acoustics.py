"""Tests unitaires de l'estimateur F0 utilise pour l'enrichissement v2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v2_speaker_enrichment import METHOD, f0_track  # noqa: E402

SR = 16000


def tone(hz: float, seconds: float = 2.0, noise: float = 0.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = 0.5 * np.sin(2 * np.pi * hz * t)
    if noise:
        x = x + np.random.default_rng(0).normal(0, noise, len(t))
    return x.astype(np.float32)


def test_method_id_is_documented():
    assert METHOD == "nccf_fft_40ms_10ms_60-400Hz_v1"


def test_f0_recovers_synthetic_tones():
    for hz in (70, 80, 120, 180, 220, 300, 380):
        f0, frames = f0_track(tone(hz), SR)
        assert frames > 0
        assert len(f0) > 0, hz
        assert abs(float(np.median(f0)) - hz) < 0.5, (hz, float(np.median(f0)))


def test_f0_recovers_tone_with_noise():
    for hz in (80, 120, 220):
        f0, _ = f0_track(tone(hz, noise=0.03), SR)
        assert abs(float(np.median(f0)) - hz) < 1.0, (hz, float(np.median(f0)))


def test_f0_ignores_silence():
    f0, frames = f0_track(np.zeros(SR, dtype=np.float32), SR)
    assert frames > 0
    assert len(f0) == 0


def test_f0_handles_too_short_audio():
    f0, frames = f0_track(np.zeros(100, dtype=np.float32), SR)
    assert frames == 0
    assert len(f0) == 0


def test_f0_stays_in_range():
    f0, _ = f0_track(tone(120, noise=0.05), SR)
    assert f0.min() >= 60.0
    assert f0.max() <= 400.0
