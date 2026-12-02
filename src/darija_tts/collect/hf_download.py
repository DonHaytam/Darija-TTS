"""Téléchargement et extraction de datasets audio réels (Hugging Face).

Trois modes, tous sans le paquet `datasets` :

* ``download_parquet_dataset`` : lit les shards parquet, extrait la colonne
  audio (octets WAV/FLAC) vers des fichiers, et écrit un manifeste CSV ;
* ``download_tar_dataset`` : télécharge des archives ``.tar`` et n'en garde
  que les fichiers qui satisfont un prédicat (utile pour écarter les copies
  augmentées) ;
* ``fetch_remote_columns`` : lit **uniquement** les colonnes demandées d'un
  parquet distant, par requêtes HTTP range — quelques mégaoctets au lieu de
  gigabytes.

Chaque échantillon conserve sa provenance : dépôt, fichier, index, licence.
"""
from __future__ import annotations

import io
import os
import shutil
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..utils import LOG, ensure_dir, md5_file, write_csv

MANIFEST_COLUMNS = [
    "id", "text_original", "audio_path_local", "source", "source_detail",
    "data_type", "license", "license_url", "license_verified", "language",
    "dialect", "dialect_region", "speaker_id", "start_time", "end_time",
    "duration", "sample_rate", "audio_md5", "transcription_source",
    "index_in_source", "split_in_source", "notes",
    # métadonnées de qualité de segment (corpus conversationnels)
    "num_speakers", "overlap_ratio", "asr_usability_score", "speaker_turns",
    "tts_ready",
]


# --------------------------------------------------------------------------- #
# Outils HF
# --------------------------------------------------------------------------- #
def _hf_fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _download_file(repo_id: str, filename: str, dest_dir: Path,
                   repo_type: str = "dataset", retries: int = 4) -> Path:
    """Télécharge un fichier du dépôt (avec reprise si déjà présent)."""
    from huggingface_hub import hf_hub_download

    dest_dir = ensure_dir(dest_dir)
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type=repo_type,
                local_dir=str(dest_dir),
            )
            return Path(local)
        except Exception as exc:  # réseau, 5xx, fichier partiel…
            last_exc = exc
            wait = min(2 ** attempt * 5, 60)
            LOG.warning("telechargement %s (essai %d/%d) : %s -> reprise dans %ds",
                        filename, attempt, retries, type(exc).__name__, wait)
            time.sleep(wait)
    raise RuntimeError(f"telechargement impossible : {filename} ({last_exc})")


def list_repo_files(repo_id: str, repo_type: str = "dataset") -> List[str]:
    from huggingface_hub import list_repo_files

    return list_repo_files(repo_id=repo_id, repo_type=repo_type)


# --------------------------------------------------------------------------- #
# Lecture de colonnes distantes
# --------------------------------------------------------------------------- #
def fetch_remote_columns(repo_id: str, filename: str, columns: Sequence[str],
                         dest_csv: Optional[Path] = None,
                         repo_type: str = "dataset") -> List[Dict[str, Any]]:
    """Lit uniquement certaines colonnes d'un parquet distant (HTTP range)."""
    import pyarrow.parquet as pq

    fs = _hf_fs()
    path = f"{repo_type}s/{repo_id}/{filename}"
    with fs.open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        available = [c for c in columns if c in pf.schema_arrow.names]
        table = pf.read(columns=available)
    rows = table.to_pylist()
    if dest_csv:
        ensure_dir(dest_csv.parent)
        write_csv(dest_csv, rows)
        LOG.info("colonnes distantes lues : %s -> %d lignes -> %s",
                 ",".join(available), len(rows), dest_csv)
    return rows


# --------------------------------------------------------------------------- #
# Datasets parquet
# --------------------------------------------------------------------------- #
def _decode_audio(value: Any) -> Optional[Tuple[bytes, Optional[int]]]:
    """Extrait (octets, sr) d'une cellule audio HF."""
    if value is None:
        return None
    if isinstance(value, dict):
        path = value.get("path")
        if path and isinstance(path, str) and Path(path).exists():
            return Path(path).read_bytes(), value.get("sampling_rate")
        raw = value.get("bytes")
        if raw:
            return raw, value.get("sampling_rate")
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value), None
    if isinstance(value, str) and Path(value).exists():
        return Path(value).read_bytes(), None
    return None


def download_parquet_dataset(
    repo_id: str,
    dest_dir: Path,
    source_id: str,
    license_id: str = "unknown",
    license_url: str = "",
    text_field: str = "text",
    audio_field: str = "audio",
    files: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    language: str = "ary",
    dialect: str = "moroccan_darija",
    speaker_field: str = "speaker",
    keep_audio: bool = True,
    delete_parquet_after: bool = True,
    extra_columns: Sequence[str] = (),
    batch_rows: int = 32,
) -> List[Dict[str, Any]]:
    """Télécharge les shards parquet et en extrait l'audio en WAV."""
    import pyarrow.parquet as pq

    dest_dir = ensure_dir(dest_dir / source_id)
    audio_dir = ensure_dir(dest_dir / "audio")
    all_files = list_repo_files(repo_id, repo_type="dataset")
    parquet_files = [f for f in (files or all_files) if f.endswith(".parquet")]
    if not parquet_files:
        raise RuntimeError(f"aucun parquet dans {repo_id}")

    columns_needed = list(extra_columns) + [text_field, audio_field, speaker_field,
                                            "start_time", "end_time", "duration_sec"]

    rows: List[Dict[str, Any]] = []
    index = 0
    for fname in parquet_files:
        LOG.info("telechargement %s", fname)
        local = _download_file(repo_id, fname, dest_dir / "_download")
        pf = pq.ParquetFile(local)
        # traitement par lots : un shard contient ~4 300 blobs audio de
        # 30 s (~4 Go en mémoire si tout est chargé d'un coup)
        batch_size = int(batch_rows or 32)
        for batch in pf.iter_batches(batch_size=batch_size,
                                     columns=[c for c in columns_needed
                                              if c in pf.schema_arrow.names]):
            data = batch.to_pydict()
            for i in range(len(data[text_field])):
                if max_samples is not None and index >= max_samples:
                    break
                text = data[text_field][i]
                if text is None or not str(text).strip():
                    continue
                audio_value = (data[audio_field][i] if audio_field in data else None)
                decoded = _decode_audio(audio_value)
                if decoded is None:
                    continue
                raw, sr_hint = decoded
                ext = ".wav" if raw[:4] == b"RIFF" else (".flac" if raw[:4] == b"fLaC" else ".bin")
                out_name = f"{source_id}_{index:06d}{ext}"
                out_path = audio_dir / out_name
                # reprise : on ne réécrit pas un fichier déjà extrait
                if keep_audio and not out_path.exists():
                    out_path.write_bytes(raw)

                row = {
                    "id": f"{source_id}_{index:06d}",
                    "text_original": str(text).strip(),
                    "audio_path_local": str(out_path) if keep_audio else "",
                    "source": source_id,
                    "source_detail": f"{repo_id}/{fname}",
                    "data_type": "public_dataset",
                    "license": license_id,
                    "license_url": license_url,
                    "license_verified": "false",
                    "language": language,
                    "dialect": dialect,
                    "dialect_region": "unknown",
                    "speaker_id": (str(data[speaker_field][i])
                                   if speaker_field in data and data[speaker_field][i] else ""),
                    "start_time": (data.get("start_time", [None])[i] if "start_time" in data else ""),
                    "end_time": (data.get("end_time", [None])[i] if "end_time" in data else ""),
                    "duration": (data.get("duration_sec", [None])[i] if "duration_sec" in data else ""),
                    "sample_rate": sr_hint or "",
                    "audio_md5": md5_file(out_path) if keep_audio and out_path.exists() else "",
                    "transcription_source": "dataset",
                    "index_in_source": index,
                    "split_in_source": fname.split("/")[-1].replace(".parquet", ""),
                    "notes": "",
                }
                for col in extra_columns:
                    if col in data:
                        row[col] = data[col][i]
                rows.append(row)
                index += 1

        if delete_parquet_after:
            try:
                local.unlink()
            except Exception:
                pass
        if max_samples is not None and index >= max_samples:
            break

    manifest = dest_dir / source_id / "manifest.csv"
    write_csv(manifest, rows, MANIFEST_COLUMNS)
    LOG.info("%s : %d echantillons -> %s", source_id, len(rows), manifest)
    return rows


# --------------------------------------------------------------------------- #
# Datasets en archives tar
# --------------------------------------------------------------------------- #
def _iter_archive(path: Path):
    """Itère sur les membres d'une archive tar *ou* zip.

    Certains dépôts HF stockent des fichiers nommés ``.tar`` qui sont en
    réalité des zip (en-tête ``PK``) : on détecte le format au vol.
    """
    with open(path, "rb") as fh:
        magic = fh.read(4)
    if magic[:2] == b"PK":
        import zipfile

        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                with zf.open(info, "r") as member:
                    yield Path(info.filename).name, member.read()
    else:
        import tarfile

        with tarfile.open(path, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                src = tf.extractfile(member)
                if src is None:
                    continue
                yield Path(member.name).name, src.read()


def download_tar_dataset(
    repo_id: str,
    dest_dir: Path,
    source_id: str,
    tsv_files: Sequence[str],
    keep_predicate: Optional[Callable[[str], bool]] = None,
    license_id: str = "unknown",
    license_url: str = "",
    language: str = "ary",
    dialect: str = "moroccan_darija",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Télécharge des archives, en extrait les WAV filtrés, et joint les TSV."""
    import csv as _csv

    dest_dir = ensure_dir(dest_dir / source_id)
    audio_dir = ensure_dir(dest_dir / "audio")
    dl_dir = ensure_dir(dest_dir / "_download")

    # 1. transcripts
    transcripts: Dict[str, Dict[str, str]] = {}
    for tsv in tsv_files:
        local = _download_file(repo_id, tsv, dl_dir)
        with local.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = _csv.DictReader(fh, delimiter="\t")
            for row in reader:
                name = (row.get("path") or "").strip()
                if not name:
                    continue
                transcripts[Path(name).name] = row

    # 2. archives
    rows: List[Dict[str, Any]] = []
    index = 0
    tar_names = [t for t in list_repo_files(repo_id, repo_type="dataset") if t.endswith(".tar")]
    for tar_name in tar_names:
        LOG.info("telechargement %s", tar_name)
        local = _download_file(repo_id, tar_name, dl_dir)
        for name, payload in _iter_archive(local):
            if not name.lower().endswith((".wav", ".flac", ".ogg")):
                continue
            if keep_predicate is not None and not keep_predicate(name):
                continue
            text_row = transcripts.get(name)
            text = (text_row or {}).get("words") or (text_row or {}).get("text") or ""
            if not text.strip():
                continue
            if max_samples is not None and index >= max_samples:
                break
            out_path = audio_dir / f"{source_id}_{index:06d}.wav"
            out_path.write_bytes(payload)
            dur = (text_row or {}).get("duration") or ""
            rows.append({
                "id": f"{source_id}_{index:06d}",
                "text_original": text.strip(),
                "audio_path_local": str(out_path),
                "source": source_id,
                "source_detail": f"{repo_id}/{tar_name}/{name}",
                "data_type": "public_dataset",
                "license": license_id,
                "license_url": license_url,
                "license_verified": "false",
                "language": language,
                "dialect": dialect,
                "dialect_region": "unknown",
                "speaker_id": "",
                "start_time": "",
                "end_time": "",
                "duration": dur,
                "sample_rate": "",
                "audio_md5": md5_file(out_path),
                "transcription_source": "dataset",
                "index_in_source": index,
                "split_in_source": tar_name.split("/")[-1],
                "notes": "",
            })
            index += 1
        try:
            local.unlink()
        except Exception:
            pass

    manifest = dest_dir / source_id / "manifest.csv"
    write_csv(manifest, rows, MANIFEST_COLUMNS)
    LOG.info("%s : %d echantillons -> %s", source_id, len(rows), manifest)
    return rows


def _size_of(repo_id: str, filename: str) -> Optional[int]:
    try:
        from huggingface_hub import HfApi

        info = HfApi().repo_info(repo_id, repo_type="dataset", files_metadata=True)
        for sibling in info.siblings or []:
            if sibling.rfilename == filename:
                return sibling.size
    except Exception:
        return None
    return None
