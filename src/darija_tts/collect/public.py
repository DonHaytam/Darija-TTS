"""Import de datasets publics (Hugging Face ou fichiers locaux).

Règle de provenance : chaque échantillon importé conserve
  * l'identifiant du dataset source et son URL ;
  * la licence et l'URL de licence ;
  * l'identifiant interne de l'échantillon dans le dataset d'origine
    (split / n° de ligne / nom de fichier) ;
  * le hash du fichier audio (permet de détecter un même enregistrement
    apparaissant dans plusieurs datasets).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from ..utils import LOG, ensure_dir, md5_file, write_csv, write_json


@dataclass
class PublicSource:
    id: str
    name: str
    license: str = "unknown"
    license_url: str = ""
    url: str = ""
    kind: str = "public_dataset"
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PublicSource":
        return cls(
            id=d.get("id", "unknown"),
            name=d.get("name", d.get("id", "unknown")),
            license=d.get("license", "unknown"),
            license_url=d.get("license_url", ""),
            url=d.get("url", ""),
            kind=d.get("kind", "public_dataset"),
            extra={k: v for k, v in d.items() if k not in
                   {"id", "name", "license", "license_url", "url", "kind"}},
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def import_hf_dataset(
    source: PublicSource,
    dest_dir: Path,
    text_field: str = "text",
    audio_field: str = "audio",
    splits: Optional[Sequence[str]] = None,
    max_samples: Optional[int] = None,
    manifest_name: str = "manifest.csv",
) -> List[Dict[str, Any]]:
    """Importe un dataset HF et renvoie les lignes de manifeste.

    Nécessite le paquet `datasets` (pip install datasets).
    """
    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover
        LOG.error("paquet 'datasets' requis pour importer %s : %s", source.id, exc)
        return []

    hf_id = source.extra.get("hf_id") or source.id
    dest_dir = ensure_dir(dest_dir / source.id)
    rows: List[Dict[str, Any]] = []
    try:
        ds = load_dataset(hf_id)
    except Exception as exc:
        LOG.error("chargement impossible de %s : %s", hf_id, exc)
        return []

    names = splits or list(ds.keys())
    for split_name in names:
        subset = ds[split_name]
        n = len(subset)
        limit = n if max_samples is None else min(n, max_samples)
        for i in range(limit):
            item = subset[i]
            text = item.get(text_field) or item.get("transcription") or item.get("sentence") or ""
            audio = item.get(audio_field) or item.get("wav") or item.get("speech")
            if isinstance(audio, dict) and audio.get("path"):
                src_path = Path(audio["path"])
            elif isinstance(audio, (str, Path)):
                src_path = Path(str(audio))
            else:
                src_path = None
            local_audio = ""
            digest = ""
            if src_path and src_path.exists():
                dst = dest_dir / f"{split_name}_{i:06d}.wav"
                shutil.copyfile(src_path, dst)
                local_audio = str(dst)
                digest = md5_file(dst)
            row = {
                "id": f"{source.id}_{split_name}_{i:06d}",
                "text_original": str(text),
                "source_id": source.id,
                "source": source.id,
                "source_detail": f"{source.name}/{split_name}",
                "source_url": source.url or f"https://huggingface.co/datasets/{hf_id}",
                "license": source.license,
                "license_url": source.license_url,
                "data_type": source.kind,
                "split_in_source": split_name,
                "index_in_source": i,
                "audio_path_local": local_audio,
                "audio_md5": digest,
                "retrieved_at": _now(),
            }
            rows.append(row)

    manifest = dest_dir / manifest_name
    write_csv(manifest, rows)
    write_json(dest_dir / "source_provenance.json", {
        "source_id": source.id,
        "name": source.name,
        "url": source.url,
        "license": source.license,
        "license_url": source.license_url,
        "imported_at": _now(),
        "n_samples": len(rows),
        "hf_id": hf_id,
        "splits": list(names),
    })
    LOG.info("%d échantillons importés depuis %s", len(rows), source.id)
    return rows


def import_local_dataset(
    source: PublicSource,
    audio_dir: Path,
    dest_dir: Path,
    text_field: str = "text",
    audio_field: str = "audio",
    manifest_name: str = "manifest.csv",
) -> List[Dict[str, Any]]:
    """Importe un dataset local (CSV/TSV de métadonnées + dossier audio)."""
    import csv

    dest_dir = ensure_dir(dest_dir / source.id)
    rows: List[Dict[str, Any]] = []
    candidates = [p for p in audio_dir.iterdir() if p.suffix.lower() in (".csv", ".tsv", ".json")]
    if not candidates:
        LOG.error("aucun fichier de métadonnées dans %s", audio_dir)
        return []
    meta_file = candidates[0]
    delim = "\t" if meta_file.suffix.lower() == ".tsv" else ","
    with meta_file.open("r", encoding="utf-8-sig", newline="") as fh:
        for i, raw in enumerate(csv.DictReader(fh, delimiter=delim)):
            text = raw.get(text_field) or raw.get("text") or ""
            audio_name = raw.get(audio_field) or raw.get("audio") or ""
            src = Path(audio_name)
            if not src.is_absolute():
                src = audio_dir / audio_name
            local_audio = ""
            digest = ""
            if src.exists():
                dst = dest_dir / f"{i:06d}{src.suffix}"
                shutil.copyfile(src, dst)
                local_audio = str(dst)
                digest = md5_file(dst)
            rows.append({
                "id": f"{source.id}_{i:06d}",
                "text_original": str(text),
                "source_id": source.id,
                "source": source.id,
                "source_detail": source.name,
                "source_url": source.url,
                "license": source.license,
                "license_url": source.license_url,
                "data_type": source.kind,
                "index_in_source": i,
                "audio_path_local": local_audio,
                "audio_md5": digest,
                "retrieved_at": _now(),
            })
    write_csv(dest_dir / manifest_name, rows)
    return rows
