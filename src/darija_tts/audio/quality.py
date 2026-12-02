"""Contrôle qualité audio : niveaux, clipping, silence, bruit, SNR, durée.

Chaque contrôle produit :
  * une métrique numérique ;
  * un verdict (`ok` / `warn` / `error` / `block`) ;
  * une action recommandée (`keep` / `flag` / `drop`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .io import (
    AudioError,
    frame_rms,
    load_audio,
    peak_dbfs,
    rms_dbfs,
    to_mono,
)

SEVERITY_ORDER = {"info": 0, "warn": 1, "error": 2, "block": 3}


@dataclass
class QualityCheck:
    name: str
    severity: str
    value: Any
    threshold: Any
    message: str
    action: str = "keep"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "check": self.name,
            "severity": self.severity,
            "value": self.value,
            "threshold": self.threshold,
            "message": self.message,
            "auto_action": self.action,
        }


@dataclass
class AudioQuality:
    path: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    checks: List[QualityCheck] = field(default_factory=list)

    # -- API -------------------------------------------------------------- #
    @property
    def flags(self) -> List[str]:
        return [c.name for c in self.checks if c.severity != "info"]

    @property
    def worst_severity(self) -> str:
        if not self.checks:
            return "info"
        return max(self.checks, key=lambda c: SEVERITY_ORDER[c.severity]).severity

    @property
    def score(self) -> float:
        """Score 0-100 (100 = parfait)."""
        penalty = {"info": 0.0, "warn": 6.0, "error": 18.0, "block": 40.0}
        score = 100.0 - sum(penalty[c.severity] for c in self.checks)
        return round(max(0.0, min(100.0, score)), 1)

    @property
    def label(self) -> str:
        s = self.score
        if s >= 85:
            return "excellent"
        if s >= 70:
            return "good"
        if s >= 50:
            return "fair"
        return "poor"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "audio_path": self.path,
            "audio_quality": self.label,
            "audio_quality_score": self.score,
            "audio_quality_flags": ";".join(self.flags),
            **{k: v for k, v in self.metrics.items()},
        }


# --------------------------------------------------------------------------- #
# Analyse
# --------------------------------------------------------------------------- #
def analyze_array(
    data: np.ndarray,
    sample_rate: int,
    channels: int = 1,
    thresholds: Optional[Dict[str, Any]] = None,
    path: str = "",
) -> AudioQuality:
    th = thresholds or {}
    min_dur = float(th.get("min_duration", 0.6))
    max_dur = float(th.get("max_duration", 20.0))
    min_rms = float(th.get("min_rms_dbfs", -34.0))
    max_rms = float(th.get("max_rms_dbfs", -8.0))
    max_clip = float(th.get("max_clipping_ratio", 0.005))
    max_silence = float(th.get("max_silence_ratio", 0.45))
    min_snr = float(th.get("min_snr_db", 12.0))
    max_dc = float(th.get("max_dc_offset", 0.02))

    mono = to_mono(data)
    duration = mono.size / sample_rate if sample_rate else 0.0
    checks: List[QualityCheck] = []
    metrics: Dict[str, Any] = {}

    # -- durée ------------------------------------------------------------- #
    if duration < min_dur:
        checks.append(QualityCheck("too_short", "error", round(duration, 3), min_dur,
                                    f"durée {duration:.2f}s < {min_dur}s", "drop"))
    elif duration > max_dur:
        checks.append(QualityCheck("too_long", "warn", round(duration, 3), max_dur,
                                    f"durée {duration:.2f}s > {max_dur}s", "flag"))
    metrics["duration"] = round(duration, 4)
    metrics["sample_rate"] = int(sample_rate)
    metrics["channels"] = int(channels)
    metrics["num_samples"] = int(mono.size)

    if mono.size == 0:
        checks.append(QualityCheck("empty_audio", "block", 0, 0, "audio vide", "drop"))
        return AudioQuality(path=path, metrics=metrics, checks=checks)

    # -- niveaux ------------------------------------------------------------ #
    rms = rms_dbfs(mono)
    peak = peak_dbfs(mono)
    metrics["rms_dbfs"] = round(rms, 2)
    metrics["peak_dbfs"] = round(peak, 2)

    if rms < min_rms:
        checks.append(QualityCheck("too_quiet", "warn", round(rms, 2), min_rms,
                                    f"niveau RMS {rms:.1f} dBFS trop bas", "flag"))
    if rms > max_rms:
        checks.append(QualityCheck("too_loud", "warn", round(rms, 2), max_rms,
                                    f"niveau RMS {rms:.1f} dBFS trop haut", "flag"))
    if peak >= -0.1:
        checks.append(QualityCheck("near_full_scale", "warn", round(peak, 2), -0.1,
                                    "crête quasi à 0 dBFS", "flag"))

    # -- clipping ------------------------------------------------------------ #
    clip_ratio = float(np.mean(np.abs(mono) >= 0.999))
    metrics["clipping_ratio"] = round(clip_ratio, 6)
    if clip_ratio > max_clip:
        checks.append(QualityCheck("clipping", "error", round(clip_ratio, 6), max_clip,
                                    f"{clip_ratio*100:.2f}% d'échantillons écrêtés", "drop"))

    # -- DC offset ----------------------------------------------------------- #
    dc = float(np.mean(mono))
    metrics["dc_offset"] = round(dc, 6)
    if abs(dc) > max_dc:
        checks.append(QualityCheck("dc_offset", "warn", round(dc, 6), max_dc,
                                    f"offset DC {dc:.4f}", "flag"))

    # -- silence & bruit ----------------------------------------------------- #
    frame_db, n_frames = frame_rms(mono, sample_rate)
    silence_thr = float(th.get("silence_threshold_dbfs", -40.0))
    silence_ratio = float(np.mean(frame_db < silence_thr))
    metrics["silence_ratio"] = round(silence_ratio, 4)

    noise_floor = float(np.percentile(frame_db, 10)) if n_frames else -120.0
    speech_level = float(np.percentile(frame_db, 90)) if n_frames else -120.0
    snr = speech_level - noise_floor if n_frames else 0.0
    metrics["noise_floor_dbfs"] = round(noise_floor, 2)
    metrics["speech_level_dbfs"] = round(speech_level, 2)
    metrics["snr_db"] = round(snr, 2)

    if silence_ratio > max_silence:
        checks.append(QualityCheck("excessive_silence", "warn", round(silence_ratio, 4),
                                    max_silence, f"{silence_ratio*100:.1f}% de silence", "flag"))
    if snr < min_snr:
        checks.append(QualityCheck("low_snr", "error", round(snr, 2), min_snr,
                                    f"SNR {snr:.1f} dB trop faible", "drop"))

    # -- symétrie stéréo ---------------------------------------------------- #
    if channels > 1 and data.ndim == 2:
        left, right = data[:, 0], data[:, 1]
        corr = float(np.corrcoef(left, right)[0, 1]) if left.size > 1 else 1.0
        metrics["stereo_correlation"] = round(corr, 4)

    return AudioQuality(path=path, metrics=metrics, checks=checks)


def analyze_file(path: str | Path, thresholds: Optional[Dict[str, Any]] = None) -> AudioQuality:
    """Analyse un fichier audio sur disque, en tolérant les fichiers corrompus."""
    p = Path(path)
    try:
        data, sr = load_audio(p)
    except AudioError as exc:
        q = AudioQuality(path=str(p), metrics={}, checks=[
            QualityCheck("corrupted_file", "block", str(exc)[:200], "fichier lisible",
                         "fichier audio corrompu ou illisible", "drop")
        ])
        return q
    except Exception as exc:  # pragma: no cover
        q = AudioQuality(path=str(p), metrics={}, checks=[
            QualityCheck("corrupted_file", "block", str(exc)[:200], "fichier lisible",
                         "erreur inattendue à la lecture", "drop")
        ])
        return q
    channels = 1 if data.ndim == 1 else int(data.shape[1])
    return analyze_array(data, sr, channels, thresholds, path=str(p))
