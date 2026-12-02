#!/usr/bin/env python
"""Ingestion idempotente d'un dataset HF au format parquet vers le staging v2.

Le script :
  1. lit les shards parquet par lots ;
  2. décode l'audio (struct bytes/path), le convertit en mono 16 kHz ;
  3. applique les seuils de qualité existants (configs/pipeline.yaml) ;
  4. valide le texte (script arabe, longueur, débit) ;
  5. détecte les doublons exacts (audio + texte) ;
  6. écrit un WAV normalisé uniquement pour les échantillons acceptés ;
  7. produit un manifeste CSV traçable (une ligne par ligne source).

Aucune donnée source n'est modifiée. Les rejets ne produisent pas de WAV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from darija_tts.audio.io import (  # noqa: E402
    normalize_rms,
    resample,
    to_mono,
    trim_silence,
    write_wav,
)
from darija_tts.audio.quality import analyze_array  # noqa: E402
from darija_tts.text.normalize import normalize_text  # noqa: E402

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
WS_RE = re.compile(r"\s+")

MANIFEST_COLUMNS = [
    "sample_id",
    "source_key",
    "source_dataset",
    "source_split",
    "source_row",
    "source_audio_path",
    "video_id",
    "text_original",
    "text_normalized",
    "text_tts",
    "script",
    "duration_seconds",
    "sample_rate",
    "channels",
    "rms_dbfs",
    "peak_dbfs",
    "snr_db",
    "silence_ratio",
    "clipping_ratio",
    "dc_offset",
    "audio_quality",
    "audio_quality_score",
    "audio_quality_flags",
    "arabic_ratio",
    "chars_per_sec",
    "num_chars",
    "text_hash",
    "audio_sha256",
    "status",
    "rejection_reason",
    "staging_audio_path",
    "license",
    "license_status",
    "license_url",
    "consent_status",
]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_source_text(text: str) -> str:
    """Nettoie les artefacts de sous-titres sans réécrire la darija."""
    t = (text or "").replace("\u200f", " ").replace("\u200e", " ")
    t = t.replace("\ufeff", " ")
    t = WS_RE.sub(" ", t).strip()
    # Marqueurs de changement de locuteur fréquents dans les sous-titres.
    while t.startswith(">>"):
        t = t[2:].lstrip(" >")
    return t.strip()


def decode_audio(value: Any, base_dir: Optional[Path]) -> Tuple[np.ndarray, int]:
    """Décode une valeur audio HF (struct bytes/path, liste, dict ou chemin)."""
    if value is None:
        raise ValueError("audio_absent")
    if isinstance(value, list):
        if not value:
            raise ValueError("audio_absent")
        return decode_audio(value[0], base_dir)
    if isinstance(value, dict):
        raw = value.get("bytes")
        if raw is not None:
            data, sr = sf.read(io.BytesIO(bytes(raw)), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)
        path = value.get("path")
        if path and base_dir is not None:
            p = Path(path)
            if not p.is_absolute():
                p = base_dir / p
            data, sr = sf.read(str(p), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32), int(sr)
    if isinstance(value, (bytes, bytearray)):
        data, sr = sf.read(io.BytesIO(bytes(value)), dtype="float32", always_2d=False)
        return np.asarray(data, dtype=np.float32), int(sr)
    raise ValueError("audio_non_decodable")


def text_metrics(text: str, duration: float) -> Dict[str, Any]:
    arabic = len(ARABIC_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    letters = arabic + latin
    ratio = arabic / letters if letters else 0.0
    chars = len(text)
    cps = chars / duration if duration > 0 else 0.0
    return {
        "arabic_ratio": round(ratio, 4),
        "chars_per_sec": round(cps, 3),
        "num_chars": chars,
    }


def validate_row(
    text: str,
    q,
    duration: float,
    arabic_ratio: float,
    cps: float,
    min_duration: float,
    max_duration: float,
    min_snr: float,
    max_silence: float,
    max_clipping: float,
    max_cps: float = 18.0,
) -> Tuple[str, str, List[str]]:
    """Retourne (status, reason, flags). status ∈ accepted|rejected."""
    flags: List[str] = list(q.flags)
    if not text:
        return "rejected", "empty_text", flags
    if duration < min_duration:
        return "rejected", "too_short", flags
    if duration > max_duration:
        return "rejected", "too_long", flags
    if q.worst_severity in ("error", "block"):
        return "rejected", f"audio_{q.worst_severity}", flags
    if q.score < 70.0:
        return "rejected", "audio_quality_below_good", flags
    if q.metrics.get("snr_db", 0.0) < min_snr:
        return "rejected", "low_snr", flags
    if q.metrics.get("silence_ratio", 0.0) > max_silence:
        return "rejected", "excessive_silence", flags
    if q.metrics.get("clipping_ratio", 0.0) > max_clipping:
        return "rejected", "clipping", flags
    if arabic_ratio < 0.5:
        return "rejected", "not_arabic_script", flags
    if not (2 <= cps <= max_cps):
        return "rejected", "chars_per_sec_outlier", flags
    if cps > 16.0:
        flags.append("high_chars_per_sec")
    return "accepted", "", flags


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-key", required=True)
    ap.add_argument("--dataset-name", required=True)
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--audio-column", default="audio")
    ap.add_argument("--text-column", default="transcription")
    ap.add_argument("--license", default="unknown")
    ap.add_argument("--license-status", default="unknown")
    ap.add_argument("--license-url", default="")
    ap.add_argument("--consent-status", default="not_applicable_public_dataset")
    ap.add_argument("--min-duration", type=float, default=0.6)
    ap.add_argument("--max-duration", type=float, default=15.0)
    ap.add_argument("--min-snr", type=float, default=12.0)
    ap.add_argument("--max-silence", type=float, default=0.45)
    ap.add_argument("--max-clipping", type=float, default=0.005)
    ap.add_argument("--max-cps", type=float, default=18.0)
    ap.add_argument("--target-sr", type=int, default=16000)
    ap.add_argument("--parquet-pattern", default="*.parquet")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    audio_dir = out_dir / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"

    done: set[str] = set()
    existing_rows: List[Dict[str, Any]] = []
    if args.resume and manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                if row.get("status") == "accepted":
                    p = Path(row.get("staging_audio_path", ""))
                    if p.exists():
                        done.add(row["sample_id"])

    parquet_files = sorted(Path(args.parquet_dir).glob(args.parquet_pattern))
    if not parquet_files:
        raise SystemExit(f"aucun parquet dans {args.parquet_dir}")

    seen_audio: Dict[str, str] = {}
    seen_text: Dict[Tuple[str, int], str] = {}
    for row in existing_rows:
        if row.get("status") != "accepted":
            continue
        if row.get("audio_sha256"):
            seen_audio[row["audio_sha256"]] = row["sample_id"]
        th = row.get("text_hash", "")
        try:
            dur_key = int(round(float(row.get("duration_seconds", 0)) * 10))
        except Exception:
            dur_key = 0
        if th:
            seen_text[(th, dur_key)] = row["sample_id"]

    stats = {"seen": 0, "accepted": 0, "rejected": 0, "duplicate": 0, "skipped": 0}
    reasons: Dict[str, int] = {}
    new_rows: List[Dict[str, Any]] = []
    global_row = 0

    for pf in parquet_files:
        parquet = pq.ParquetFile(pf)
        for batch in parquet.iter_batches(batch_size=128):
            for record in batch.to_pylist():
                global_row += 1
                if args.limit and global_row > args.limit:
                    break
                stats["seen"] += 1
                source_path = ""
                audio_val = record.get(args.audio_column)
                if isinstance(audio_val, dict):
                    source_path = str(audio_val.get("path") or "")
                elif isinstance(audio_val, list) and audio_val and isinstance(audio_val[0], dict):
                    source_path = str(audio_val[0].get("path") or "")
                video_id = ""
                if source_path:
                    # Les chemins anassdabaghi sont de la forme <video_id>_<segment>.wav.
                    m = re.match(r"^([A-Za-z0-9_-]{11})_\d+\.wav$", Path(source_path).name)
                    if m:
                        video_id = m.group(1)

                sample_id = f"{args.source_key}_{global_row - 1:06d}"
                if sample_id in done:
                    stats["skipped"] += 1
                    continue

                text = clean_source_text(str(record.get(args.text_column) or ""))
                base = {
                    "sample_id": sample_id,
                    "source_key": args.source_key,
                    "source_dataset": args.dataset_name,
                    "source_split": args.split,
                    "source_row": global_row - 1,
                    "source_audio_path": source_path,
                    "video_id": video_id,
                    "text_original": text,
                    "license": args.license,
                    "license_status": args.license_status,
                    "license_url": args.license_url,
                    "consent_status": args.consent_status,
                }

                try:
                    data, sr = decode_audio(audio_val, pf.parent)
                    data = to_mono(data)
                    if sr != args.target_sr:
                        data = resample(data, sr, args.target_sr)
                    data, _, _ = trim_silence(data, args.target_sr, -40.0, 50.0)
                    data = normalize_rms(data, -20.0, -1.0)
                except Exception as exc:
                    row = {**base, "status": "rejected", "rejection_reason": f"decode_error:{type(exc).__name__}"}
                    new_rows.append(row)
                    stats["rejected"] += 1
                    reasons["decode_error"] = reasons.get("decode_error", 0) + 1
                    continue

                q = analyze_array(data, args.target_sr, 1)
                duration = float(q.metrics.get("duration", 0.0))
                tm = text_metrics(text, duration)
                status, reason, flags = validate_row(
                    text, q, duration, tm["arabic_ratio"], tm["chars_per_sec"],
                    args.min_duration, args.max_duration, args.min_snr,
                    args.max_silence, args.max_clipping, args.max_cps,
                )

                nt = normalize_text(text) if text else None
                text_hash = nt.text_key if nt else ""
                pcm_hash = sha256(np.asarray(data, dtype="<f4").tobytes())
                dur_key = int(round(duration * 10))

                if status == "accepted":
                    if pcm_hash in seen_audio:
                        status, reason = "rejected", "duplicate_audio"
                    elif text_hash and (text_hash, dur_key) in seen_text:
                        status, reason = "rejected", "duplicate_text_duration"

                row = {
                    **base,
                    "text_normalized": nt.text_normalized if nt else "",
                    "text_tts": nt.text_tts if nt else "",
                    "script": nt.script if nt else "none",
                    "duration_seconds": round(duration, 4),
                    "sample_rate": args.target_sr,
                    "channels": 1,
                    "rms_dbfs": q.metrics.get("rms_dbfs"),
                    "peak_dbfs": q.metrics.get("peak_dbfs"),
                    "snr_db": q.metrics.get("snr_db"),
                    "silence_ratio": q.metrics.get("silence_ratio"),
                    "clipping_ratio": q.metrics.get("clipping_ratio"),
                    "dc_offset": q.metrics.get("dc_offset"),
                    "audio_quality": q.label,
                    "audio_quality_score": q.score,
                    "audio_quality_flags": ";".join(flags),
                    "arabic_ratio": tm["arabic_ratio"],
                    "chars_per_sec": tm["chars_per_sec"],
                    "num_chars": tm["num_chars"],
                    "text_hash": text_hash,
                    "audio_sha256": pcm_hash,
                    "status": status,
                    "rejection_reason": reason,
                    "staging_audio_path": "",
                }

                if status == "accepted":
                    dst = audio_dir / f"{sample_id}.wav"
                    write_wav(dst, data, args.target_sr, 16)
                    row["staging_audio_path"] = str(dst)
                    seen_audio[pcm_hash] = sample_id
                    if text_hash:
                        seen_text[(text_hash, dur_key)] = sample_id
                    stats["accepted"] += 1
                else:
                    stats["rejected"] += 1
                    if reason.startswith("duplicate"):
                        stats["duplicate"] += 1
                    reasons[reason] = reasons.get(reason, 0) + 1

                new_rows.append(row)
            if args.limit and global_row >= args.limit:
                break
        if args.limit and global_row >= args.limit:
            break
        print(f"[{args.source_key}] {pf.name}: cumul accepted={stats['accepted']} rejected={stats['rejected']}", flush=True)

    # Écriture atomique du manifeste complet (existant + nouveau).
    all_rows = existing_rows + new_rows
    tmp = manifest_path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in MANIFEST_COLUMNS})
    tmp.replace(manifest_path)

    summary = {
        "source_key": args.source_key,
        "dataset": args.dataset_name,
        "stats": stats,
        "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "manifest": str(manifest_path),
        "audio_dir": str(audio_dir),
    }
    (out_dir / "ingest_summary.json").write_text(
        __import__("json").dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(__import__("json").dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
