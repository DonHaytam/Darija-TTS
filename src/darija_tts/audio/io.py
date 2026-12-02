"""Lecture / écriture / normalisation des fichiers audio.

Dépendances : numpy (+ scipy pour le rééchantillonnage, + soundfile pour les
formats non-WAV).  Le module fonctionne en mode dégradé : si `soundfile` est
absent, seuls les WAV PCM sont gérés via `scipy.io.wavfile`.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..utils import LOG, ensure_dir

try:  # pragma: no cover
    import soundfile as sf

    HAS_SOUNDFILE = True
except Exception:  # pragma: no cover
    sf = None
    HAS_SOUNDFILE = False

try:  # pragma: no cover
    from scipy import signal as _sp_signal

    HAS_SCIPY = True
except Exception:  # pragma: no cover
    _sp_signal = None
    HAS_SCIPY = False


class AudioError(RuntimeError):
    """Erreur de lecture audio (fichier corrompu, format non supporté...)."""


@dataclass
class AudioInfo:
    path: str
    sample_rate: int
    channels: int
    num_samples: int
    duration: float
    format: str = "wav"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "num_samples": self.num_samples,
            "duration": round(self.duration, 4),
            "format": self.format,
        }


# --------------------------------------------------------------------------- #
# Lecture
# --------------------------------------------------------------------------- #
def _read_wav_stdlib(path: Path) -> Tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sampwidth == 2:
        data = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        vals = (raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16))
        vals = np.where(vals & 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float32) / 8388608.0
    else:
        raise AudioError(f"profondeur de bits non supportée : {sampwidth * 8}")
    if n_channels > 1:
        data = data.reshape(-1, n_channels)
    return data, sr


def load_audio(path: str | Path) -> Tuple[np.ndarray, int]:
    """Charge un fichier audio. Retourne (data float32 [n, ch] ou [n], sr)."""
    p = Path(path)
    if not p.exists():
        raise AudioError(f"fichier absent : {p}")
    suffix = p.suffix.lower()
    if suffix in (".wav", ".wave") and not HAS_SOUNDFILE:
        data, sr = _read_wav_stdlib(p)
        return data, sr
    if not HAS_SOUNDFILE:
        raise AudioError(
            f"format '{suffix}' non supporté sans soundfile (pip install soundfile) : {p}"
        )
    try:
        data, sr = sf.read(str(p), always_2d=False, dtype="float32")
    except Exception as exc:  # pragma: no cover
        raise AudioError(f"lecture impossible ({exc}) : {p}") from exc
    return np.asarray(data, dtype=np.float32), int(sr)


def probe(path: str | Path) -> AudioInfo:
    """Métadonnées audio sans décodage complet (rapide)."""
    p = Path(path)
    suffix = p.suffix.lower().lstrip(".")
    if HAS_SOUNDFILE:
        try:
            info = sf.info(str(p))
            frames = info.frames
            sr = info.samplerate
            ch = info.channels
        except Exception as exc:
            raise AudioError(f"fichier corrompu ou illisible ({exc}) : {p}") from exc
    else:
        try:
            with wave.open(str(p), "rb") as wf:
                frames = wf.getnframes()
                sr = wf.getframerate()
                ch = wf.getnchannels()
        except Exception as exc:
            raise AudioError(f"fichier corrompu ou illisible ({exc}) : {p}") from exc
    duration = frames / sr if sr else 0.0
    return AudioInfo(str(p), int(sr), int(ch), int(frames), float(duration), suffix)


# --------------------------------------------------------------------------- #
# Transformations
# --------------------------------------------------------------------------- #
def to_mono(data: np.ndarray) -> np.ndarray:
    if data.ndim == 1:
        return data
    return data.mean(axis=1).astype(np.float32)


def resample(data: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Rééchantillonne un signal mono."""
    if sr_in == sr_out or data.size == 0:
        return data.astype(np.float32)
    if HAS_SCIPY:
        g = np.gcd(int(sr_in), int(sr_out))
        up, down = int(sr_out // g), int(sr_in // g)
        return _sp_signal.resample_poly(data.astype(np.float64), up, down).astype(np.float32)
    # repli : interpolation linéaire (acceptable pour un upsampling)
    n_out = int(round(len(data) * sr_out / sr_in))
    x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=True)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=True)
    return np.interp(x_new, x_old, data).astype(np.float32)


def rms_dbfs(data: np.ndarray) -> float:
    if data.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(data.astype(np.float64)))))
    return 20.0 * np.log10(rms) if rms > 0 else -120.0


def peak_dbfs(data: np.ndarray) -> float:
    if data.size == 0:
        return -120.0
    peak = float(np.max(np.abs(data)))
    return 20.0 * np.log10(peak) if peak > 0 else -120.0


def frame_rms(data: np.ndarray, sr: int, frame_ms: float = 25.0, hop_ms: float = 10.0):
    """RMS par trame, retourne (valeurs_dbfs, n_frames)."""
    frame_len = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if data.size < frame_len:
        return np.array([rms_dbfs(data)]), 1
    n_frames = 1 + (data.size - frame_len) // hop
    idx = np.arange(frame_len)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = data[idx].astype(np.float64)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    return db, n_frames


def trim_silence(data: np.ndarray, sr: int, threshold_dbfs: float = -40.0,
                 keep_pad_ms: float = 50.0) -> Tuple[np.ndarray, float, float]:
    """Supprime les silences de début/fin. Retourne (signal, start_s, end_s)."""
    if data.size == 0:
        return data, 0.0, 0.0
    db, _ = frame_rms(data, sr)
    voiced = np.where(db > threshold_dbfs)[0]
    if voiced.size == 0:
        return data, 0.0, data.size / sr
    hop = max(1, int(sr * 10 / 1000))
    pad = int(sr * keep_pad_ms / 1000)
    start = max(0, voiced[0] * hop - pad)
    end = min(data.size, (voiced[-1] + 1) * hop + pad)
    return data[start:end], start / sr, end / sr


def normalize_rms(data: np.ndarray, target_dbfs: float = -20.0,
                  peak_ceiling_dbfs: float = -1.0) -> np.ndarray:
    """Normalisation du niveau (RMS) avec plafond crête."""
    if data.size == 0:
        return data
    current = rms_dbfs(data)
    if current <= -119.0:
        return data
    gain = 10 ** ((target_dbfs - current) / 20.0)
    out = data * gain
    peak = float(np.max(np.abs(out)))
    ceiling = 10 ** (peak_ceiling_dbfs / 20.0)
    if peak > ceiling > 0:
        out = out * (ceiling / peak)
    return out.astype(np.float32)


def write_wav(path: str | Path, data: np.ndarray, sr: int, bit_depth: int = 16) -> Path:
    """Écrit un WAV mono (16 bits par défaut)."""
    p = Path(path)
    ensure_dir(p.parent)
    data = np.asarray(data, dtype=np.float32)
    if data.ndim > 1:
        data = to_mono(data)
    if bit_depth == 16:
        clipped = np.clip(data, -1.0, 1.0)
        ints = (clipped * 32767.0).astype("<i2")
        if HAS_SOUNDFILE:
            sf.write(str(p), clipped, sr, subtype="PCM_16")
        else:
            with wave.open(str(p), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(ints.tobytes())
    elif bit_depth == 32:
        if HAS_SOUNDFILE:
            sf.write(str(p), data, sr, subtype="FLOAT")
        else:
            write_wav(p, data, sr, 16)
    else:
        raise ValueError(f"profondeur non supportée : {bit_depth}")
    return p


def convert_with_ffmpeg(src: str | Path, dst: str | Path, sr: int = 22050) -> bool:
    """Conversion via ffmpeg (mp3/m4a -> wav). Retourne True si succès."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    ensure_dir(Path(dst).parent)
    cmd = [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
        return True
    except Exception as exc:  # pragma: no cover
        LOG.warning("ffmpeg a échoué pour %s : %s", src, exc)
        return False


def standardize(
    src: str | Path,
    dst: str | Path,
    target_sr: int = 22050,
    apply_loudness: bool = True,
    trim: bool = True,
    silence_threshold_dbfs: float = -40.0,
    target_rms_dbfs: float = -20.0,
    peak_ceiling_dbfs: float = -1.0,
    bit_depth: int = 16,
) -> Dict[str, Any]:
    """Normalise un fichier vers le format commun du dataset.

    Retourne les métadonnées du fichier produit.
    """
    data, sr = load_audio(src)
    original_channels = 1 if data.ndim == 1 else int(data.shape[1])
    original_sample_rate = int(sr)
    mono = to_mono(data)
    if sr != target_sr:
        mono = resample(mono, sr, target_sr)
        sr = target_sr
    trimmed = False
    if trim:
        mono, _, _ = trim_silence(mono, sr, silence_threshold_dbfs)
        trimmed = True
    if apply_loudness:
        mono = normalize_rms(mono, target_rms_dbfs, peak_ceiling_dbfs)
    write_wav(dst, mono, sr, bit_depth)
    return {
        "sample_rate": sr,
        "channels": 1,
        "num_samples": int(mono.size),
        "duration": round(mono.size / sr, 4),
        "original_channels": original_channels,
        "original_sample_rate": original_sample_rate,
        "trimmed": trimmed,
    }
