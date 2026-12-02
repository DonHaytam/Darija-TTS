"""Helpers transverses : I/O CSV UTF-8, hash, configuration, journalisation."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

LOGGER_NAME = "darija_tts"


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    if name == LOGGER_NAME:
        return logger
    return logger.getChild(name)


LOG = get_logger()


# --------------------------------------------------------------------------- #
# Chemins
# --------------------------------------------------------------------------- #
def ensure_dir(path: os.PathLike | str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def read_csv(path: os.PathLike | str) -> List[Dict[str, str]]:
    """Lit un CSV UTF-8 (tolère le BOM Excel) et renvoie une liste de dicts."""
    p = Path(path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def write_csv(
    path: os.PathLike | str,
    rows: Iterable[Dict[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
) -> int:
    """Écrit un CSV UTF-8 avec BOM (compatible Excel/Navicat) et retourne n lignes."""
    p = Path(path)
    ensure_dir(p.parent)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with p.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
    return len(rows)


def write_json(path: os.PathLike | str, obj: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: os.PathLike | str) -> Any:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Hash / identifiants
# --------------------------------------------------------------------------- #
def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha1_file(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def md5_file(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def make_id(prefix: str, *parts: str) -> str:
    """Identifiant déterministe et lisible : prefix_<sha1 court>."""
    digest = hashlib.sha1("||".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


# --------------------------------------------------------------------------- #
# Texte générique
# --------------------------------------------------------------------------- #
def strip_accents(text: str) -> str:
    """Supprime les diacritiques latins (utile pour Arabizi)."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def first_non_empty(*values: Any) -> str:
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def chunked(seq: Sequence[Any], size: int) -> Iterator[List[Any]]:
    for i in range(0, len(seq), size):
        yield list(seq[i : i + size])
