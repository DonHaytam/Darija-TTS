"""Tests de l'ingestion d'enregistrements et du contrôle des licences."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.collect.ingest import (  # noqa: E402
    _speaker_from_name,
    find_audio_files,
    ingest,
    read_sidecar,
)
from darija_tts.collect.licenses import (  # noqa: E402
    canonical_license_id,
    load_verifications,
    record_verification,
    save_verifications,
    verification_status,
)


# --------------------------------------------------------------------------- #
# Détection de locuteur
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,expected", [
    ("spk001_0001", "spk001"),
    ("spk001", "spk001"),
    ("speaker12_004", "speaker12"),
    ("spk_flat_0001", "spk-flat"),
])
def test_speaker_from_name(name, expected):
    assert _speaker_from_name(name) == expected


def test_speaker_from_name_returns_none():
    assert _speaker_from_name("randomfile") is None


# --------------------------------------------------------------------------- #
# Sidecars
# --------------------------------------------------------------------------- #
def test_read_sidecar_txt_and_json(tmp_path):
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"x")
    (tmp_path / "a.txt").write_text("شنو كاير؟\n", encoding="utf-8")
    assert read_sidecar(audio) == "شنو كاير؟"

    audio2 = tmp_path / "b.wav"
    audio2.write_bytes(b"x")
    (tmp_path / "b.json").write_text(json.dumps({"transcription": "واخا"}), encoding="utf-8")
    assert read_sidecar(audio2) == "واخا"


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def _make_wav(path: Path, seconds: float = 1.0, sr: int = 22050) -> None:
    import numpy as np
    import soundfile as sf

    t = np.arange(int(seconds * sr)) / sr
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 140 * t)).astype("float32"), sr)


def test_ingest_detects_speakers_and_texts(tmp_path):
    src = tmp_path / "incoming"
    (src / "spk001").mkdir(parents=True)
    (src / "spk002").mkdir(parents=True)

    for i in range(2):
        p = src / "spk001" / f"spk001_{i:04d}.wav"
        _make_wav(p)
        (p.with_suffix(".txt")).write_text(f"جملة رقم {i}", encoding="utf-8")
    for i in range(2):
        _make_wav(src / "spk002" / f"spk002_{i:04d}.wav")

    dest = tmp_path / "raw"
    report = ingest(src, dest, transcriber=None, quality_thresholds={})

    assert report.n_files == 4
    assert report.n_speakers == 2
    assert report.n_text == 2
    assert report.n_no_text == 2
    assert set(report.speakers) == {"spk001", "spk002"}

    manifest = dest / "manifest.csv"
    assert manifest.exists()
    content = manifest.read_text(encoding="utf-8-sig")
    assert "spk001" in content and "spk002" in content

    # les fichiers ont bien été copiés
    copied = find_audio_files(dest)
    assert len(copied) == 4


def test_ingest_is_idempotent(tmp_path):
    src = tmp_path / "incoming"
    src.mkdir()
    _make_wav(src / "spk001_0000.wav")
    dest = tmp_path / "raw"
    ingest(src, dest, transcriber=None, quality_thresholds={})
    first = (dest / "manifest.csv").read_text(encoding="utf-8-sig")
    ingest(src, dest, transcriber=None, quality_thresholds={})
    second = (dest / "manifest.csv").read_text(encoding="utf-8-sig")
    assert first.count("\n") == second.count("\n")


def test_ingest_reports_corrupted_file(tmp_path):
    src = tmp_path / "incoming"
    src.mkdir()
    (src / "spk001_0000.wav").write_bytes(b"RIFFjunkjunk")
    report = ingest(src, tmp_path / "raw", transcriber=None, quality_thresholds={})
    assert report.n_errors == 1


# --------------------------------------------------------------------------- #
# Licences
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("text,expected", [
    ("cc-by-sa-4.0", "cc-by-sa-4.0"),
    ("CC BY 4.0", "cc-by-4.0"),
    ("CC BY-NC-ND 4.0", "cc-by-nc-nd-4.0"),
    ("MIT License", "mit"),
    ("CC0 1.0", "cc0-1.0"),
    ("Creative Commons Attribution-ShareAlike 4.0", "cc-by-sa-4.0"),
])
def test_canonical_license_id(text, expected):
    assert canonical_license_id(text) == expected


def test_verification_roundtrip(tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    entry = record_verification(
        cfg_dir, "doda_audio", status="confirmed", license_id="MIT",
        verified_by="tester", note="lu sur la fiche",
    )
    assert entry["status"] == "confirmed"
    assert verification_status(cfg_dir, "doda_audio") == "confirmed"

    data = load_verifications(cfg_dir)
    assert "doda_audio" in data["verifications"]

    # une source jamais vérifiée est « pending »
    assert verification_status(cfg_dir, "autre_source") == "pending"

    save_verifications(cfg_dir, load_verifications(cfg_dir))
    assert (cfg_dir / "licenses_verified.yaml").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
