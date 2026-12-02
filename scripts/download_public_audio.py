"""Télécharge l'audio réel marocain (darija) et l'extrait en WAV + manifeste.

Sources (non gated, aucune authentification requise) :
  * makiour/dvoice-Darija      : lecture de phrases par des locuteurs marocains
                                 -> on ne garde que les originaux (les copies
                                 augmentées sont écartées : elles déforment la voix)
  * adiren7/darija_speech_to_text : conversation en darija (Apache-2.0)
                                 -> corpus ASR : on marque tts_ready=false

Usage :
    python scripts/download_public_audio.py --root D:\\\\darija-tts\\data
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.collect.hf_download import (  # noqa: E402
    download_parquet_dataset,
    download_tar_dataset,
    fetch_remote_columns,
)
from darija_tts.utils import LOG, read_csv, write_csv  # noqa: E402

# --- Dvoice : on ne conserve que les fichiers d'origine (nom UUID) --------- #
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.wav$", re.I)

AUGMENTED_PREFIXES = (
    "augmentation_", "speed_perturbation", "frequency_dropout",
    "time_dropout", "clipping", "noise_", "pitch_",
)

METADATA_REPO = "EtMmohammedHafsati/darija_speech_to_text_metadata_full"
METADATA_FILES = [
    "data/train-00000-of-00003.parquet",
    "data/train-00001-of-00003.parquet",
    "data/train-00002-of-00003.parquet",
    "data/validation-00000-of-00001.parquet",
    "data/test-00000-of-00001.parquet",
]
METADATA_COLUMNS = [
    "text", "start_time", "end_time", "duration_sec", "num_speakers",
    "overlap_speech", "overlap_ratio", "asr_usability_score", "speaker_turns",
    "source_split_original",
]


def _is_original(name: str) -> bool:
    if UUID_RE.match(name):
        return True
    stem = name.rsplit(".", 1)[0]
    if any(stem.startswith(p) for p in AUGMENTED_PREFIXES):
        return False
    return False


def _key(text: str, start, end) -> str:
    try:
        t = float(start)
        e = float(end)
    except (TypeError, ValueError):
        t, e = -1.0, -1.0
    return f"{round(t,2)}|{round(e,2)}|{(text or '').strip()[:60]}"


def download_dvoice(root: Path) -> int:
    dest = root / "raw" / "public_datasets"
    rows = download_tar_dataset(
        repo_id="makiour/dvoice-Darija",
        dest_dir=dest,
        source_id="dvoice_darija",
        tsv_files=["transcript/ar/train.tsv", "transcript/ar/test.tsv",
                   "transcript/ar/dev.tsv"],
        keep_predicate=_is_original,
        license_id="unknown",
        license_url="https://huggingface.co/datasets/makiour/dvoice-Darija",
        language="ary",
        dialect="moroccan_darija",
    )
    LOG.info("Dvoice : %d segments originaux retenus", len(rows))
    return len(rows)


def download_adiren7(root: Path) -> int:
    dest = root / "raw" / "public_datasets"

    # 1. métadonnées de qualité (colonnes distantes : quelques Mo)
    meta_rows: list = []
    for fname in METADATA_FILES:
        try:
            meta_rows += fetch_remote_columns(METADATA_REPO, fname, METADATA_COLUMNS)
        except Exception as exc:
            LOG.warning("métadonnées indisponibles pour %s : %s", fname, exc)
    lookup = {}
    for row in meta_rows:
        lookup[_key(row.get("text", ""), row.get("start_time"), row.get("end_time"))] = row
    LOG.info("métadonnées de qualité chargées : %d segments", len(lookup))

    # 2. audio
    rows = download_parquet_dataset(
        repo_id="adiren7/darija_speech_to_text",
        dest_dir=dest,
        source_id="adiren7_darija_stt",
        license_id="Apache-2.0",
        license_url="https://huggingface.co/datasets/adiren7/darija_speech_to_text",
        text_field="text",
        audio_field="audio",
        language="ary",
        dialect="moroccan_darija",
        keep_audio=True,
        delete_parquet_after=True,
    )

    # 3. jointure des métadonnées + drapeau tts_ready
    n_ready = 0
    for row in rows:
        key = _key(row["text_original"], row.get("start_time"), row.get("end_time"))
        meta = lookup.get(key)
        if meta:
            row["num_speakers"] = meta.get("num_speakers", "")
            row["overlap_ratio"] = meta.get("overlap_ratio", "")
            row["asr_usability_score"] = meta.get("asr_usability_score", "")
            row["speaker_turns"] = meta.get("speaker_turns", "")
            dur = float(meta.get("duration_sec") or 0)
            usable = (float(meta.get("num_speakers") or 9) == 1
                      and float(meta.get("overlap_ratio") or 1) < 0.05
                      and dur <= 12.0
                      and float(meta.get("asr_usability_score") or 0) >= 0.8)
        else:
            dur = 0.0
            usable = False
        row["tts_ready"] = "true" if usable else "false"
        n_ready += int(usable)

    manifest = dest / "adiren7_darija_stt" / "manifest.csv"
    write_csv(manifest, rows)
    LOG.info("adiren7 : %d segments, %d marqués tts_ready", len(rows), n_ready)
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/darija-tts-data")
    ap.add_argument("--only", choices=["dvoice", "adiren7", "all"], default="all")
    args = ap.parse_args()
    root = Path(args.root)

    if args.only in ("dvoice", "all"):
        download_dvoice(root)
    if args.only in ("adiren7", "all"):
        download_adiren7(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
