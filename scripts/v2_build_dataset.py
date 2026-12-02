#!/usr/bin/env python
"""Assemble le dataset v2.0.0 sans modifier la release v1.0.0.

Sources :
  * v1.0.0 (outputs/tts_final) ;
  * echantillons recuperes (data/staging_v2/recovered/manifest.csv) ;
  * nouvelles sources publiques (manifests d'ingestion).

Le script est idempotent : les fichiers audio deja materialises et de meme
taille sont conserves. Aucun fichier v1 n'est modifie. Les empreintes audio
sont calculees sur le PCM int16 effectivement stocke dans la release, ce qui
rend la deduplication independante des en-tetes WAV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from darija_tts.text.normalize import normalize_text  # noqa: E402

V1_COLUMNS = [
    "sample_id", "audio_path", "source", "source_id", "dataset_split",
    "text_original", "text_normalized", "text_tts", "text_arabizi", "language",
    "dialect", "text_verified", "transcription_status", "audio_format",
    "sample_rate", "channels", "duration_seconds", "audio_quality",
    "audio_quality_status", "audio_status", "speaker_id", "speaker_description",
    "speaker_gender", "speaker_age_range", "speaker_accent", "speaker_region",
    "speaker_voice_characteristics", "speaker_metadata_status", "source_name",
    "source_url", "license", "license_status", "attribution", "collection_date",
    "review_status", "quality_flags", "duplicate_status", "tts_ready",
    "exclusion_reason",
]

EXTRA_COLUMNS = [
    "consent_status", "license_url", "access_conditions", "source_dataset",
    "source_row", "source_audio_path", "video_id", "speaker_group",
    "audio_sha256", "text_hash", "validation_status", "rejection_reason",
    "transcription_source",
]

V2_COLUMNS = V1_COLUMNS + EXTRA_COLUMNS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def materialize(src: Path, dst: Path, prefer_link: bool = True) -> str:
    """Materialise un audio dans la release. Retourne 'link', 'copy' ou 'exists'."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if abs(dst.stat().st_size - src.stat().st_size) <= 128:
            return "exists"
        raise RuntimeError(f"conflit de taille pour {dst}")
    if prefer_link:
        try:
            os.link(src, dst)
            return "link"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def pcm_fingerprint(path: Path) -> Tuple[str, float, int, int]:
    """SHA-256 du PCM int16 stocke, duree et format."""
    data, sr = sf.read(str(path), dtype="int16", always_2d=False)
    arr = np.asarray(data, dtype="<i2")
    if arr.ndim > 1:
        arr = arr[:, 0]
    return hashlib.sha256(arr.tobytes()).hexdigest(), arr.size / sr, sr, (1 if np.asarray(data).ndim == 1 else np.asarray(data).shape[1])


def base_record() -> Dict[str, Any]:
    return {k: "" for k in V2_COLUMNS}


def speaker_profiles(v1_rows: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    prof: Dict[str, Dict[str, str]] = {}
    for r in v1_rows:
        sid = r["speaker_id"] or "unknown"
        if sid in prof:
            continue
        prof[sid] = {
            "speaker_description": r["speaker_description"],
            "speaker_gender": r["speaker_gender"],
            "speaker_age_range": r["speaker_age_range"],
            "speaker_accent": r["speaker_accent"],
            "speaker_region": r["speaker_region"],
            "speaker_voice_characteristics": r["speaker_voice_characteristics"],
            "speaker_metadata_status": r["speaker_metadata_status"],
        }
    return prof


def v1_records(prof: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = load_csv(ROOT / "outputs/tts_final/metadata.csv")
    out: List[Dict[str, Any]] = []
    for r in rows:
        rec = base_record()
        rec.update(r)
        rec.update({
            "dataset_split": "",
            "consent_status": "not_applicable_public_dataset",
            "license_url": (
                "https://huggingface.co/datasets/atlasia/DODa-audio-dataset"
                if r["source"] == "doda_audio" else ""
            ),
            "access_conditions": "public",
            "source_dataset": "atlasia/DODa-audio-dataset" if r["source"] == "doda_audio" else "dvoice",
            "source_row": "",
            "source_audio_path": f"outputs/tts_final/audio/{r['sample_id']}.wav",
            "video_id": "",
            "speaker_group": (
                r["speaker_id"] if r["speaker_id"] and r["speaker_id"] != "unknown"
                else f"dvoice:{r['sample_id']}"
            ),
            "audio_sha256": "",
            "text_hash": normalize_text(r["text_original"]).text_key if r["text_original"] else "",
            "validation_status": "accepted_v1",
            "rejection_reason": "",
            "transcription_source": "source_dataset",
            "tts_ready": "true",
        })
        out.append(rec)
    return out


def recovered_records(prof: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    p = ROOT / "data/staging_v2/recovered/manifest.csv"
    if not p.exists():
        return []
    out: List[Dict[str, Any]] = []
    for r in load_csv(p):
        if r.get("status") != "accepted":
            continue
        src = r.get("source", "")
        spk = r.get("speaker_id") or "unknown"
        prof_row = prof.get(spk, {})
        doda = src == "doda_audio"
        rec = base_record()
        rec.update({
            "sample_id": r["sample_id"],
            "source": src,
            "source_id": f"recovered:{r['sample_id']}",
            "text_original": r["text_original"],
            "text_normalized": r["text_normalized"],
            "text_tts": r["text_tts"],
            "language": "ary",
            "dialect": "moroccan_darija",
            "text_verified": "true",
            "transcription_status": "verified",
            "audio_format": "wav",
            "sample_rate": "16000",
            "channels": "1",
            "duration_seconds": r["duration_seconds"],
            "audio_quality": r["audio_quality"],
            "audio_quality_status": r["audio_quality"],
            "audio_status": "approved",
            "speaker_id": spk,
            "speaker_description": prof_row.get("speaker_description") or (
                "Unidentified speaker (dvoice)" if not spk or spk == "unknown" else f"Moroccan Darija speaker ({spk})"
            ),
            "speaker_gender": prof_row.get("speaker_gender") or "unknown",
            "speaker_age_range": prof_row.get("speaker_age_range") or "unknown",
            "speaker_accent": prof_row.get("speaker_accent") or "unknown",
            "speaker_region": prof_row.get("speaker_region") or "unknown",
            "speaker_voice_characteristics": prof_row.get("speaker_voice_characteristics") or "unknown",
            "speaker_metadata_status": prof_row.get("speaker_metadata_status") or ("partial" if spk != "unknown" else "not_provided"),
            "source_name": "DODa (recovered)" if doda else "dvoice (recovered)",
            "source_url": "https://huggingface.co/datasets/atlasia/DODa-audio-dataset" if doda else "",
            "license": "MIT" if doda else "CC0-1.0",
            "license_status": "pending" if doda else "confirmed",
            "attribution": "AtlasIA - Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025" if doda else "",
            "collection_date": "",
            "review_status": "approved",
            "quality_flags": r.get("audio_quality_flags", ""),
            "duplicate_status": "unique",
            "tts_ready": "true",
            "exclusion_reason": "",
            "consent_status": "not_applicable_public_dataset",
            "license_url": "https://huggingface.co/datasets/atlasia/DODa-audio-dataset" if doda else "",
            "access_conditions": "public",
            "source_dataset": "atlasia/DODa-audio-dataset" if doda else "dvoice",
            "source_row": "",
            "source_audio_path": r["audio_path"],
            "video_id": "",
            "speaker_group": spk if spk != "unknown" else f"dvoice:{r['sample_id']}",
            "audio_sha256": r["audio_sha256"],
            "text_hash": r["text_hash"],
            "validation_status": "accepted_revalidated",
            "rejection_reason": "",
            "transcription_source": "source_dataset",
        })
        out.append(rec)
    return out


def new_source_records(
    manifest: Path,
    source_key: str,
    source_name: str,
    source_url: str,
    license_text: str,
    license_status: str,
    access_conditions: str,
) -> List[Dict[str, Any]]:
    if not manifest.exists():
        return []
    out: List[Dict[str, Any]] = []
    for r in load_csv(manifest):
        if r.get("status") != "accepted":
            continue
        video = r.get("video_id", "")
        group = f"video:{video}" if video else f"sample:{r['sample_id']}"
        rec = base_record()
        rec.update({
            "sample_id": r["sample_id"],
            "source": source_key,
            "source_id": f"{source_name}#row={r.get('source_row', '')}",
            "text_original": r["text_original"],
            "text_normalized": r["text_normalized"],
            "text_tts": r["text_tts"],
            "language": "ary",
            "dialect": "moroccan_darija",
            "text_verified": "false",
            "transcription_status": "source_subtitle_unverified",
            "audio_format": "wav",
            "sample_rate": "16000",
            "channels": "1",
            "duration_seconds": r["duration_seconds"],
            "audio_quality": r["audio_quality"],
            "audio_quality_status": r["audio_quality"],
            "audio_status": "approved",
            "speaker_id": "unknown",
            "speaker_description": "Unidentified speaker from a public YouTube-sourced corpus",
            "speaker_gender": "unknown",
            "speaker_age_range": "unknown",
            "speaker_accent": "unknown",
            "speaker_region": "unknown",
            "speaker_voice_characteristics": "unknown",
            "speaker_metadata_status": "not_provided",
            "source_name": source_name,
            "source_url": source_url,
            "license": license_text,
            "license_status": license_status,
            "attribution": source_name,
            "collection_date": "2026-12-01",
            "review_status": "accepted_automated",
            "quality_flags": r.get("audio_quality_flags", ""),
            "duplicate_status": "unique",
            "tts_ready": "true",
            "exclusion_reason": "",
            "consent_status": "not_applicable_public_dataset",
            "license_url": source_url,
            "access_conditions": access_conditions,
            "source_dataset": source_name,
            "source_row": r.get("source_row", ""),
            "source_audio_path": r.get("staging_audio_path", ""),
            "video_id": video,
            "speaker_group": group,
            "audio_sha256": r.get("audio_sha256", ""),
            "text_hash": r.get("text_hash", ""),
            "validation_status": "accepted_source_text_unverified",
            "rejection_reason": "",
            "transcription_source": "source_subtitles",
        })
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/tts_v2")
    ap.add_argument("--version", default="darija-tts-v2.0.0")
    ap.add_argument("--no-recovered", action="store_true")
    ap.add_argument("--no-anass", action="store_true")
    ap.add_argument("--no-kandir", action="store_true")
    args = ap.parse_args()

    out_dir = ROOT / args.out
    audio_out = out_dir / "audio"
    audio_out.mkdir(parents=True, exist_ok=True)

    prof = speaker_profiles(load_csv(ROOT / "outputs/tts_final/metadata.csv"))

    records: List[Dict[str, Any]] = []
    records.extend(v1_records(prof))
    if not args.no_recovered:
        records.extend(recovered_records(prof))
    if not args.no_anass:
        records.extend(new_source_records(
            ROOT / "data/staging_v2/anassdabaghi_tts_darija/ingested/manifest.csv",
            "anassdabaghi_tts_darija", "anassdabaghi/tts_darija",
            "https://huggingface.co/datasets/anassdabaghi/tts_darija",
            "apache-2.0 (cardData) / cc-by-4.0 (README)", "conflicting", "public",
        ))
    if not args.no_kandir:
        records.extend(new_source_records(
            ROOT / "data/staging_v2/kandir_darija_tts_clean/ingested/manifest.csv",
            "kandir_darija_tts_clean", "KandirResearch/DarijaTTS-clean",
            "https://huggingface.co/datasets/KandirResearch/DarijaTTS-clean",
            "not_specified", "not_specified", "public",
        ))

    # -- materialisation + empreinte PCM -------------------------------------
    modes: Counter = Counter()
    hashed: List[Dict[str, Any]] = []
    failed: Counter = Counter()
    for rec in records:
        sid = rec["sample_id"]
        src_rel = rec.get("source_audio_path") or ""
        src = Path(src_rel)
        if not src.is_absolute():
            src = ROOT / src
        if not src.exists():
            failed["audio_missing"] += 1
            continue
        dst = audio_out / f"{sid}.wav"
        v1 = rec["validation_status"] == "accepted_v1"
        modes[materialize(src, dst, prefer_link=not v1)] += 1
        try:
            digest, dur, sr, ch = pcm_fingerprint(dst)
        except Exception:
            failed["audio_unreadable"] += 1
            continue
        if sr != 16000 or ch != 1:
            failed["audio_format_mismatch"] += 1
            continue
        rec["audio_sha256"] = digest
        rec["duration_seconds"] = f"{dur:.4f}"
        rec["audio_path"] = str(Path(args.out) / "audio" / f"{sid}.wav").replace("\\", "/")
        if not rec.get("text_hash") and rec.get("text_original"):
            rec["text_hash"] = normalize_text(rec["text_original"]).text_key
        hashed.append(rec)

    # -- deduplication globale (priorite v1 > recovered > nouvelles sources) --
    seen_audio: Dict[str, str] = {}
    seen_text: Dict[str, str] = {}
    accepted: List[Dict[str, Any]] = []
    dropped: Counter = Counter()
    for rec in hashed:
        sid = rec["sample_id"]
        if rec["audio_sha256"] in seen_audio:
            dropped["duplicate_audio"] += 1
            (audio_out / f"{sid}.wav").unlink(missing_ok=True)
            continue
        if rec["text_hash"] and rec["text_hash"] in seen_text:
            dropped["duplicate_text"] += 1
            (audio_out / f"{sid}.wav").unlink(missing_ok=True)
            continue
        seen_audio[rec["audio_sha256"]] = sid
        if rec["text_hash"]:
            seen_text[rec["text_hash"]] = sid
        accepted.append(rec)

    # -- metadata.csv ---------------------------------------------------------
    with (out_dir / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=V2_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for rec in accepted:
            w.writerow({k: rec.get(k, "") for k in V2_COLUMNS})

    # -- speakers.csv ---------------------------------------------------------
    spk: Dict[str, Dict[str, Any]] = {}
    for rec in accepted:
        sid = rec["speaker_id"] or "unknown"
        s = spk.setdefault(sid, {
            "speaker_id": sid,
            "gender": rec.get("speaker_gender") or "unknown",
            "age_range": rec.get("speaker_age_range") or "unknown",
            "dialect_region": rec.get("speaker_region") or "unknown",
            "language": "ary",
            "voice_type": "unspecified",
            "speech_style": "unspecified",
            "recording_environment": "unknown",
            "microphone": "unknown",
            "sample_rate": "16000",
            "consent_status": "not_applicable_public_dataset",
            "consent_reference": "",
            "consent_date": "",
            "consent_scope": "",
            "can_publish": "unknown",
            "can_commercialize": "unknown",
            "anonymize": "false",
            "num_utterances": 0,
            "total_duration": 0.0,
            "notes": "Source-provided speaker label; identity not independently verified."
            if sid not in ("unknown",) else "Speaker identity not provided by the source.",
        })
        s["num_utterances"] += 1
        s["total_duration"] += float(rec["duration_seconds"])
    speaker_cols = [
        "speaker_id", "gender", "age_range", "dialect_region", "language",
        "voice_type", "speech_style", "recording_environment", "microphone",
        "sample_rate", "consent_status", "consent_reference", "consent_date",
        "consent_scope", "can_publish", "can_commercialize", "anonymize",
        "num_utterances", "total_duration", "notes",
    ]
    with (out_dir / "speakers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=speaker_cols, extrasaction="ignore")
        w.writeheader()
        for s in sorted(spk.values(), key=lambda x: (-x["num_utterances"], x["speaker_id"])):
            s["total_duration"] = round(s["total_duration"], 3)
            w.writerow(s)

    # -- manifest.jsonl -------------------------------------------------------
    with (out_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for rec in accepted:
            f.write(json.dumps({
                "sample_id": rec["sample_id"],
                "audio": rec["audio_path"],
                "audio_path": rec["audio_path"],
                "audio_sha256": rec["audio_sha256"],
                "text": rec["text_tts"] or rec["text_original"],
                "text_original": rec["text_original"],
                "text_normalized": rec["text_normalized"],
                "duration": rec["duration_seconds"],
                "duration_seconds": float(rec["duration_seconds"]),
                "sample_rate": 16000,
                "speaker_id": rec["speaker_id"],
                "speaker_group": rec["speaker_group"],
                "source": rec["source"],
                "source_url": rec["source_url"],
                "license": rec["license"],
                "license_status": rec["license_status"],
                "text_hash": rec["text_hash"],
                "validation_status": rec["validation_status"],
            }, ensure_ascii=False) + "\n")

    # -- statistics.json ------------------------------------------------------
    total_dur = sum(float(r["duration_seconds"]) for r in accepted)
    identified = sorted(k for k in spk if k not in ("", "unknown"))
    stats = {
        "version": args.version,
        "total_utterances": len(accepted),
        "total_duration_seconds": round(total_dur, 2),
        "total_duration_hours": round(total_dur / 3600, 4),
        "num_speakers": len(spk),
        "num_identified_speakers": len(identified),
        "num_speaker_groups": len({r["speaker_group"] for r in accepted}),
        "num_sources": len(set(r["source"] for r in accepted)),
        "sources": dict(Counter(r["source"] for r in accepted).most_common()),
        "source_hours": {
            k: round(sum(float(r["duration_seconds"]) for r in accepted if r["source"] == k) / 3600, 4)
            for k in sorted(set(r["source"] for r in accepted))
        },
        "speakers": {
            k: {
                "utterances": v["num_utterances"],
                "duration_hours": round(v["total_duration"] / 3600, 4),
            }
            for k, v in sorted(spk.items(), key=lambda kv: -kv[1]["num_utterances"])
        },
        "quality": dict(Counter(r["audio_quality"] for r in accepted).most_common()),
        "validation_status": dict(Counter(r["validation_status"] for r in accepted).most_common()),
        "dropped_duplicates": dict(dropped),
        "rejected_at_build": dict(failed),
        "materialization": dict(modes),
    }
    (out_dir / "statistics.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # -- version + checksums --------------------------------------------------
    version = {
        "version": args.version,
        "created": "2026-12-01",
        "baseline": "darija-tts-v1.0.0",
        "total_utterances": len(accepted),
        "total_duration_hours": round(total_dur / 3600, 4),
        "num_speakers": len(spk),
        "num_identified_speakers": len(identified),
        "num_sources": len(set(r["source"] for r in accepted)),
        "license_gate": "none (license preserved as metadata)",
        "frozen": True,
        "notes": "Transcripts from public YouTube sources are source-provided and not independently verified; see v2 reports.",
    }
    (out_dir / "dataset_version.json").write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")

    checksums = {}
    for name in ("metadata.csv", "speakers.csv", "manifest.jsonl", "statistics.json", "dataset_version.json"):
        checksums[f"{args.out.replace(chr(92), '/')}/{name}"] = sha256_file(out_dir / name)
    (out_dir / "checksums.json").write_text(json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("dropped:", dict(dropped), "failed:", dict(failed), "materialization:", dict(modes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
