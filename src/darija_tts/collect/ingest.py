"""Ingestion d'enregistrements humains réels.

Le dossier reçu peut être organisé de plusieurs façons ; le scanner les
reconnaît automatiquement :

  1. **un sous-dossier par locuteur** (le plus simple) :::

        incoming/
          spk001/ 001.wav 002.wav ...
          spk002/ ...

  2. **un préfixe de locuteur dans le nom du fichier** :::

        incoming/
          spk001_001.wav spk001_002.wav spk002_001.wav

  3. **fichiers à plat** : le locuteur est alors forcé via `--speaker`.

Le texte de chaque utterance est recherché dans cet ordre :

  1. **fichier sidecar** ``<nom>.txt`` (une ligne) ou ``<nom>.json``
     (champ ``text`` / ``transcription`` / ``sentence``) ;
  2. **tableau de correspondance** ``texts.csv`` / ``transcripts.csv`` dans le
     dossier (``stem``/``file``/``id`` + ``text``) ;
  3. **transcription ASR** (si un backend est installé) ;
  4. sinon : l'échantillon est marqué « sans texte » et part en revue humaine.

Chaque fichier est techniquement inspecté (durée, fréquence, canaux,
niveau) afin de détecter immédiatement les fichiers corrompus ou inutilisables.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..audio.quality import analyze_file
from ..utils import LOG, ensure_dir, md5_file, write_csv

AUDIO_EXT = {".wav", ".wave", ".mp3", ".m4a", ".mp4", ".flac", ".ogg", ".opus",
             ".aac", ".wma", ".aiff", ".aif"}

SPEAKER_PATTERNS = [
    # spk001_0001.wav / speaker12-004.wav
    re.compile(r"^(?P<spk>[A-Za-z]{2,12}[_-]?\d{1,4})[_\-.]", re.IGNORECASE),
    # spk_flat_0001.wav -> spk-flat
    re.compile(r"^(?P<spk>[A-Za-z]{2,12})[_-](?P<mid>[A-Za-z]{2,12})[_-]\d{1,4}", re.IGNORECASE),
    # spk001 / speaker12
    re.compile(r"^(?P<spk>[A-Za-z]{2,12}[_-]?\d{1,4})$", re.IGNORECASE),
]

TEXT_SIDE_CAR_FIELDS = ("text", "transcription", "sentence", "content", "label")


@dataclass
class IngestItem:
    path: Path
    speaker_id: str
    text: str = ""
    text_source: str = ""          # sidecar | table | asr | none
    duration: Optional[float] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    quality: str = ""
    quality_flags: str = ""
    md5: str = ""
    errors: List[str] = field(default_factory=list)


@dataclass
class IngestReport:
    n_files: int = 0
    n_text: int = 0
    n_no_text: int = 0
    n_errors: int = 0
    n_speakers: int = 0
    speakers: Dict[str, int] = field(default_factory=dict)
    manifest_path: str = ""
    items: List[IngestItem] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_files": self.n_files,
            "n_with_text": self.n_text,
            "n_without_text": self.n_no_text,
            "n_errors": self.n_errors,
            "n_speakers": self.n_speakers,
            "files_per_speaker": self.speakers,
            "manifest": self.manifest_path,
        }


# --------------------------------------------------------------------------- #
# Détection
# --------------------------------------------------------------------------- #
def _speaker_from_name(name: str) -> Optional[str]:
    for pattern in SPEAKER_PATTERNS:
        m = pattern.match(name)
        if m:
            parts = [m.group("spk")]
            if m.groupdict().get("mid"):
                parts.append(m.group("mid"))
            return "-".join(p for p in parts if p).replace("_", "-").lower()
    return None


def _sanitize(text: str) -> str:
    text = re.sub(r"[^\w\-.]+", "_", text, flags=re.UNICODE)
    return re.sub(r"_+", "_", text).strip("_") or "item"


def find_audio_files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXT)


def load_text_table(root: Path) -> Dict[str, str]:
    """Charge `texts.csv` / `transcripts.csv` présent dans le dossier."""
    mapping: Dict[str, str] = {}
    for name in ("texts.csv", "transcripts.csv", "text.csv", "transcription.csv"):
        path = root / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("stem") or row.get("file") or row.get("filename")
                       or row.get("id") or row.get("name") or "").strip()
                text = (row.get("text") or row.get("transcription")
                        or row.get("sentence") or "").strip()
                if not key or not text:
                    continue
                key = Path(key).stem
                mapping[key] = text
                mapping[key.lower()] = text
        LOG.info("table de correspondance chargée : %s (%d entrées)", name, len(mapping))
    return mapping


def read_sidecar(path: Path) -> Optional[str]:
    stem = path.with_suffix("")
    for ext in (".txt", ".json"):
        side = stem.with_suffix(ext)
        if not side.exists():
            continue
        try:
            if ext == ".txt":
                content = side.read_text(encoding="utf-8-sig").strip()
                if content:
                    # un sidecar peut contenir plusieurs lignes : on prend la 1re
                    return content.splitlines()[0].strip()
            else:
                data = json.loads(side.read_text(encoding="utf-8-sig"))
                if isinstance(data, str):
                    return data.strip()
                if isinstance(data, dict):
                    for field in TEXT_SIDE_CAR_FIELDS:
                        if data.get(field):
                            return str(data[field]).strip()
        except Exception as exc:
            LOG.warning("sidecar illisible %s : %s", side, exc)
    return None


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def ingest(
    src: Path,
    dest_root: Path,
    speaker_id: Optional[str] = None,
    language: str = "ary",
    dialect: str = "moroccan_darija",
    dialect_region: str = "unknown",
    license_id: str = "consented",
    source_id: str = "recording",
    copy: bool = True,
    transcriber: Any = None,
    quality_thresholds: Optional[Dict[str, Any]] = None,
    speaker_cards: Optional[Dict[str, Dict[str, Any]]] = None,
) -> IngestReport:
    """Ingère un dossier d'enregistrements dans `raw/recordings`.

    Retourne un rapport + écrit/ met à jour `raw/recordings/manifest.csv`.
    """
    src = Path(src)
    dest_root = ensure_dir(dest_root)
    report = IngestReport()
    if not src.exists():
        raise FileNotFoundError(f"dossier introuvable : {src}")

    files = find_audio_files(src)
    if not files:
        raise FileNotFoundError(f"aucun fichier audio dans {src}")
    report.n_files = len(files)

    text_table = load_text_table(src)
    cards = speaker_cards or {}

    # -- regroupement par locuteur ----------------------------------------- #
    groups: Dict[str, List[Path]] = {}
    for path in files:
        if speaker_id:
            spk = speaker_id
        elif path.parent != src and path.parent.name:
            spk = _sanitize(path.parent.name)
        else:
            spk = _speaker_from_name(path.stem)
        spk = spk or "unknown_speaker"
        groups.setdefault(spk, []).append(path)

    # -- traitement fichier par fichier ------------------------------------ #
    for spk, paths in sorted(groups.items()):
        card = cards.get(spk, {})
        report.speakers[spk] = len(paths)
        spk_dir = ensure_dir(dest_root / spk)
        for i, path in enumerate(paths):
            item = IngestItem(path=path, speaker_id=spk)

            # 1. texte
            text = read_sidecar(path)
            if text:
                item.text, item.text_source = text, "sidecar"
            elif path.stem.lower() in text_table or path.stem in text_table:
                item.text = text_table.get(path.stem) or text_table.get(path.stem.lower())
                item.text_source = "table"

            # 2. copie
            target_name = f"{spk}_{i:04d}{path.suffix.lower()}"
            target = spk_dir / target_name
            if copy:
                shutil.copyfile(path, target)
            else:
                target = path
            item.path = target

            # 3. inspection technique
            try:
                q = analyze_file(target, quality_thresholds or {})
                item.duration = q.metrics.get("duration")
                item.sample_rate = q.metrics.get("sample_rate")
                item.channels = q.metrics.get("channels")
                item.quality = q.label
                item.quality_flags = ";".join(q.flags)
                item.md5 = md5_file(target)
                if "corrupted_file" in q.flags:
                    item.errors.append("fichier corrompu")
                    report.n_errors += 1
            except Exception as exc:
                item.errors.append(str(exc))
                report.n_errors += 1

            # 4. transcription ASR de secours
            if not item.text and transcriber is not None and getattr(transcriber, "available", False):
                res = transcriber.transcribe(target)
                if res.get("text"):
                    item.text = res["text"]
                    item.text_source = "asr"

            if item.text:
                report.n_text += 1
            else:
                report.n_no_text += 1

            report.items.append(item)

    report.n_speakers = len(groups)

    # -- écriture du manifeste --------------------------------------------- #
    manifest_path = dest_root / "manifest.csv"
    existing = []
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
            existing = list(csv.DictReader(fh))
    existing_ids = {r.get("id") for r in existing}
    existing_paths = {r.get("audio_path_local") for r in existing}

    rows: List[Dict[str, Any]] = []
    for item in report.items:
        # identifiant STABLE (hash du chemin, pas hash() de Python qui varie
        # d'un processus à l'autre)
        digest = hashlib.sha1(str(item.path).encode("utf-8")).hexdigest()[:10]
        sid = f"{item.speaker_id}_{digest}"
        if sid in existing_ids:
            continue
        card = cards.get(item.speaker_id, {})
        rows.append({
            "id": sid,
            "text_original": item.text,
            "speaker_id": item.speaker_id,
            "audio_path_local": str(item.path),
            "source": source_id,
            "source_detail": f"{source_id}/{item.speaker_id}",
            "data_type": "human_recording",
            "license": license_id,
            "license_url": "",
            "license_verified": "true" if license_id == "consented" else "false",
            "language": language,
            "dialect": dialect,
            "dialect_region": card.get("dialect_region") or dialect_region,
            "style": card.get("speech_style") or "read_speech",
            "gender": card.get("gender") or "",
            "consent_status": card.get("consent_status") or "unknown",
            "transcription_source": item.text_source,
            "duration": item.duration or "",
            "sample_rate": item.sample_rate or "",
            "channels": item.channels or "",
            "audio_md5": item.md5,
            "notes": ";".join(item.errors),
        })

    all_rows = existing + rows
    fieldnames = list(all_rows[0].keys()) if all_rows else []
    write_csv(manifest_path, all_rows, fieldnames)
    report.manifest_path = str(manifest_path)
    LOG.info("ingestion : %d fichiers, %d avec texte, %d sans texte -> %s",
             report.n_files, report.n_text, report.n_no_text, manifest_path)
    return report


def build_manifest_template(dest_root: Path, columns: Sequence[str]) -> Path:
    """Écrit un modèle de manifeste (à remplir à la main) lisible par Excel."""
    dest_root = ensure_dir(dest_root)
    path = dest_root / "manifest_template.csv"
    write_csv(path, [], list(columns))
    return path
