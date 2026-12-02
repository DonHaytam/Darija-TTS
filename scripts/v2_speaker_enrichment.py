#!/usr/bin/env python
"""Enrichissement locuteur + analyse acoustique de darija-tts v2.0.0.

Deux etapes independantes :

  --stage acoustics   calcule les mesures par utterance dans un cache reprenable
  --stage merge       fusionne le cache dans metadata.csv / manifest.jsonl,
                      construit speaker_profiles.csv et speaker_groups.csv,
                      met a jour speakers.csv, statistics.json,
                      dataset_version.json et checksums.json

Aucun audio ni transcript n'est modifie. Aucune identite de locuteur n'est
deduite de la voix : le genre, l'age et la region restent `unknown` sauf
information explicitement fournie par la source.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs" / "tts_v2"
CACHE = ROOT / "data" / "interim" / "v2_acoustics.csv"

# ---------------------------------------------------------------------------
# Parametres acoustiques (documentes dans reports/speaker_acoustic_analysis.md)
# ---------------------------------------------------------------------------
PITCH_FMIN = 60.0
PITCH_FMAX = 400.0
PITCH_WIN_MS = 40.0
PITCH_HOP_MS = 10.0
PITCH_VOICING_THRESHOLD = 0.50
PITCH_OCTAVE_RATIO = 0.90
SILENCE_FRAME_MS = 20.0
SILENCE_HOP_MS = 10.0
SILENCE_THRESHOLD_DBFS = -45.0
CLIPPING_THRESHOLD = 0.999
METHOD = "nccf_fft_40ms_10ms_60-400Hz_v1"

ENRICH_COLUMNS = [
    "acoustic_status",
    "acoustic_pitch_mean_hz",
    "acoustic_pitch_std_hz",
    "acoustic_pitch_median_hz",
    "acoustic_pitch_iqr_hz",
    "acoustic_voiced_ratio",
    "acoustic_rms_dbfs",
    "acoustic_peak_dbfs",
    "acoustic_silence_ratio",
    "acoustic_clipping_ratio",
    "acoustic_speaking_rate_wps",
    "acoustic_word_count",
    "acoustic_method",
    "speaker_metadata_confidence",
    "speaker_metadata_provenance",
]

COLUMN_DESCRIPTIONS = {
    "acoustic_status": "Acoustic pass result; pitch fields are empty unless ok/low_voiced",
    "acoustic_pitch_mean_hz": "Mean F0 over voiced frames, Hz (NCCF method)",
    "acoustic_pitch_std_hz": "Standard deviation of F0 over voiced frames, Hz",
    "acoustic_pitch_median_hz": "Median F0 over voiced frames, Hz",
    "acoustic_pitch_iqr_hz": "Interquartile range of F0 over voiced frames, Hz",
    "acoustic_voiced_ratio": "Share of frames classified as voiced",
    "acoustic_rms_dbfs": "RMS level in dBFS",
    "acoustic_peak_dbfs": "Peak level in dBFS",
    "acoustic_silence_ratio": "Share of 20 ms frames below -45 dBFS",
    "acoustic_clipping_ratio": "Share of samples with absolute value >= 0.999",
    "acoustic_speaking_rate_wps": "Transcript words / duration; estimate, not forced alignment",
    "acoustic_word_count": "Whitespace tokens in text_tts",
    "acoustic_method": "Method identifier shared by all acoustic fields",
    "speaker_metadata_confidence": "source_provided_unverified | group_only_not_identity | not_provided",
    "speaker_metadata_provenance": "Free-text origin of speaker metadata; never an identity claim",
}

PROFILE_COLUMNS = [
    "speaker_id",
    "speaker_group",
    "source",
    "source_speaker_id",
    "speaker_gender",
    "speaker_age_range",
    "speaker_region",
    "speaker_accent",
    "voice_pitch_mean",
    "voice_pitch_std",
    "speaking_rate",
    "voice_characteristics",
    "utterance_count",
    "total_duration_seconds",
    "metadata_confidence",
    "metadata_provenance",
    "verification_status",
    "acoustic_utterances",
    "acoustic_method",
]

CACHE_COLUMNS = [
    "sample_id",
    "acoustic_status",
    "duration_seconds",
    "sample_rate",
    "channels",
    "rms_dbfs",
    "peak_dbfs",
    "silence_ratio",
    "clipping_ratio",
    "dc_offset",
    "pitch_mean_hz",
    "pitch_std_hz",
    "pitch_median_hz",
    "pitch_iqr_hz",
    "voiced_ratio",
    "word_count",
    "speaking_rate_wps",
    "method",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path: Path, rows, fieldnames) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    tmp.replace(path)


def fmt(value, digits: int = 3):
    if value is None:
        return ""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    return round(float(value), digits)


def frame_signal(x: np.ndarray, sr: int, win_ms: float, hop_ms: float):
    win = max(1, int(sr * win_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    if len(x) < win:
        return None, win, hop
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx], win, hop


def f0_track(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """F0 par NCCF non biaise (autocorrelation normalisee par l'energie).

    Retourne (frequences voisees en Hz, nombre total de frames).
    """
    frames, win, hop = frame_signal(x, sr, PITCH_WIN_MS, PITCH_HOP_MS)
    if frames is None:
        return np.array([]), 0
    n = frames.shape[0]
    fr = frames.astype(np.float64)
    fr -= fr.mean(axis=1, keepdims=True)
    nfft = 1 << (2 * win - 1).bit_length()
    spec = np.fft.rfft(fr, nfft)
    autocorr = np.fft.irfft(spec * np.conj(spec), nfft)[:, :win]
    energy = np.concatenate(
        [np.zeros((n, 1)), np.cumsum(fr ** 2, axis=1)], axis=1
    )
    total = energy[:, -1]
    lo = max(1, int(sr / PITCH_FMAX))
    hi = min(int(sr / PITCH_FMIN), win - 2)
    if hi <= lo:
        return np.array([]), n
    lags = np.arange(lo, hi + 1)
    numerator = autocorr[:, lo:hi + 1]
    denominator = np.sqrt(
        np.maximum(energy[:, win - lags] * (total[:, None] - energy[:, lags]), 1e-12)
    )
    nccf = numerator / denominator
    peak = nccf.max(axis=1)
    best = lo + nccf.argmax(axis=1)
    rows = np.arange(n)

    # Correction d'octave : si un sous-multiple du lag est presque aussi fort,
    # c'est la vraie periode (evite 2x/3x/4x la periode).
    base = best.copy()
    for divisor in (2, 3, 4):
        cand = np.round(base / divisor).astype(int)
        ok = (cand >= lo) & (cand < best)
        value = nccf[rows, np.clip(cand - lo, 0, len(lags) - 1)]
        take = ok & (value >= PITCH_OCTAVE_RATIO * peak)
        best = np.where(take & (cand < best), cand, best)

    def at(lag):
        return nccf[rows, np.clip(lag - lo, 0, len(lags) - 1)]

    y0, y1, y2 = at(best - 1), at(best), at(best + 1)
    denom = y0 - 2 * y1 + y2
    delta = np.where(
        np.abs(denom) > 1e-9,
        0.5 * (y0 - y2) / np.where(np.abs(denom) > 1e-9, denom, 1.0),
        0.0,
    )
    delta = np.clip(delta, -1.0, 1.0)
    f0 = sr / (best + delta)

    rms = np.sqrt((fr ** 2).mean(axis=1))
    gate = max(1e-4, 0.05 * float(np.percentile(rms, 95))) if n else 1e-4
    voiced = (
        (peak > PITCH_VOICING_THRESHOLD)
        & (rms > gate)
        & (f0 >= PITCH_FMIN)
        & (f0 <= PITCH_FMAX)
    )
    return f0[voiced], n


def analyse_file(path: Path, text: str) -> dict:
    out = {key: "" for key in CACHE_COLUMNS}
    out["sample_id"] = path.stem
    out["method"] = METHOD
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception as exc:  # noqa: BLE001 - trace l'echec, n'invente rien
        out["acoustic_status"] = "decode_error"
        out["method"] = f"{METHOD}:{type(exc).__name__}"
        return out
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float32)
    duration = len(x) / sr if sr else 0.0
    out["duration_seconds"] = fmt(duration)
    out["sample_rate"] = sr
    out["channels"] = 1
    if duration <= 0:
        out["acoustic_status"] = "empty_audio"
        return out
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(x)))
    out["rms_dbfs"] = fmt(20 * math.log10(max(rms, 1e-12)))
    out["peak_dbfs"] = fmt(20 * math.log10(max(peak, 1e-12)))
    out["dc_offset"] = fmt(float(np.mean(x)), 6)
    out["clipping_ratio"] = fmt(float(np.mean(np.abs(x) >= CLIPPING_THRESHOLD)), 6)

    frames, _, _ = frame_signal(x, sr, SILENCE_FRAME_MS, SILENCE_HOP_MS)
    if frames is not None:
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        frame_db = 20 * np.log10(np.maximum(frame_rms, 1e-12))
        out["silence_ratio"] = fmt(float(np.mean(frame_db < SILENCE_THRESHOLD_DBFS)), 4)

    words = len(text.split()) if text else 0
    out["word_count"] = words
    out["speaking_rate_wps"] = fmt(words / duration, 4) if words else ""

    f0, n_frames = f0_track(x, sr)
    if n_frames == 0:
        out["acoustic_status"] = "too_short"
        return out
    if len(f0) == 0:
        out["acoustic_status"] = "no_voiced_frames"
        out["voiced_ratio"] = 0.0
        return out
    out["voiced_ratio"] = fmt(len(f0) / n_frames, 4)
    out["pitch_mean_hz"] = fmt(float(np.mean(f0)))
    out["pitch_std_hz"] = fmt(float(np.std(f0)))
    out["pitch_median_hz"] = fmt(float(np.median(f0)))
    out["pitch_iqr_hz"] = fmt(float(np.percentile(f0, 75) - np.percentile(f0, 25)))
    out["acoustic_status"] = (
        "ok" if len(f0) / n_frames >= 0.10 and len(f0) >= 5 else "low_voiced"
    )
    return out


# ---------------------------------------------------------------------------
# Etape 1 : acoustique
# ---------------------------------------------------------------------------
def stage_acoustics(limit: int | None = None) -> dict:
    rows, _ = read_csv(DATASET / "metadata.csv")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if CACHE.is_file():
        cached, _ = read_csv(CACHE)
        done = {r["sample_id"] for r in cached}
        print(f"cache existant : {len(done)} utterances")
    todo = [r for r in rows if r["sample_id"] not in done]
    if limit:
        todo = todo[:limit]
    print(f"a analyser : {len(todo)} / {len(rows)}")

    new_file = not CACHE.is_file() or CACHE.stat().st_size == 0
    mode = "w" if new_file else "a"
    handle = CACHE.open(mode, encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(handle, fieldnames=CACHE_COLUMNS, extrasaction="ignore")
    if new_file:
        writer.writeheader()
    failures = Counter()
    for i, row in enumerate(todo, 1):
        audio = ROOT / row["audio_path"]
        if not audio.is_file():
            result = {key: "" for key in CACHE_COLUMNS}
            result.update(
                sample_id=row["sample_id"],
                acoustic_status="missing_audio",
                method=METHOD,
            )
        else:
            result = analyse_file(
                audio, row.get("text_tts") or row.get("text_normalized") or ""
            )
            result["sample_id"] = row["sample_id"]
        writer.writerow(result)
        failures[result["acoustic_status"]] += 1
        if i % 500 == 0:
            handle.flush()
        if i % 2000 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}  {dict(failures)}", flush=True)
    handle.close()
    return {"analysed": len(todo), "statuses": dict(failures), "cache": str(CACHE)}


# ---------------------------------------------------------------------------
# Etape 2 : fusion et profils
# ---------------------------------------------------------------------------
def confidence_for(row: dict) -> tuple[str, str]:
    source = row["source"]
    speaker_id = row["speaker_id"]
    if source == "doda_audio" and speaker_id != "unknown":
        return (
            "source_provided_unverified",
            "atlasia/DODa-audio-dataset speaker label (not independently verified)",
        )
    if source == "anassdabaghi_tts_darija":
        return (
            "group_only_not_identity",
            "YouTube video ID used as group key; not a verified speaker identity",
        )
    if source == "kandir_darija_tts_clean":
        return ("not_provided", "source dataset publishes no speaker metadata")
    if source == "dvoice_darija":
        return ("not_provided", "source dataset publishes no speaker metadata")
    return ("not_provided", "no speaker metadata available")


def verification_for(confidence: str) -> str:
    if confidence == "source_provided_unverified":
        return "source_label_unverified"
    return "not_verified"


def aggregate(rows, key_fn):
    buckets = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)
    out = []
    for key, items in buckets.items():
        durations = [float(r["duration_seconds"]) for r in items]
        words = sum(int(r["acoustic_word_count"]) for r in items if r["acoustic_word_count"])
        pitch = [
            float(r["acoustic_pitch_median_hz"])
            for r in items
            if r["acoustic_pitch_median_hz"] not in ("", None)
        ]
        conf = Counter(r["speaker_metadata_confidence"] for r in items).most_common(1)[0][0]
        prov = Counter(r["speaker_metadata_provenance"] for r in items).most_common(1)[0][0]
        first = items[0]
        out.append(
            {
                "speaker_id": first["speaker_id"],
                "speaker_group": key,
                "source": ",".join(sorted({r["source"] for r in items})),
                "source_speaker_id": (
                    first["speaker_id"]
                    if first["source"] == "doda_audio" and first["speaker_id"] != "unknown"
                    else "not_provided"
                ),
                "speaker_gender": first.get("speaker_gender", "unknown") or "unknown",
                "speaker_age_range": first.get("speaker_age_range", "unknown") or "unknown",
                "speaker_region": first.get("speaker_region", "unknown") or "unknown",
                "speaker_accent": first.get("speaker_accent", "unknown") or "unknown",
                "voice_pitch_mean": fmt(np.mean(pitch)) if pitch else "",
                "voice_pitch_std": fmt(np.std(pitch)) if len(pitch) >= 2 else "",
                "speaking_rate": fmt(words / sum(durations), 4) if words else "",
                "voice_characteristics": (
                    first.get("speaker_voice_characteristics", "unknown") or "unknown"
                ),
                "utterance_count": len(items),
                "total_duration_seconds": fmt(sum(durations)),
                "metadata_confidence": conf,
                "metadata_provenance": prov,
                "verification_status": verification_for(conf),
                "acoustic_utterances": len(pitch),
                "acoustic_method": METHOD,
            }
        )
    return out


def stage_merge() -> dict:
    rows, columns = read_csv(DATASET / "metadata.csv")
    if ENRICH_COLUMNS[0] in columns:
        raise SystemExit("metadata.csv deja enrichi : rien a faire")
    backup = ROOT / "data" / "interim" / "pre_enrichment_backup"
    backup.mkdir(parents=True, exist_ok=True)
    for name in (
        "metadata.csv", "speakers.csv", "manifest.jsonl", "statistics.json",
        "dataset_version.json", "checksums.json",
    ):
        shutil.copy2(DATASET / name, backup / name)
    cache_rows, _ = read_csv(CACHE)
    cache = {}
    for row in cache_rows:
        cache[row["sample_id"]] = row
    if len(cache) != len(rows):
        missing = [r["sample_id"] for r in rows if r["sample_id"] not in cache]
        raise SystemExit(
            f"cache acoustique incomplet : {len(cache)} / {len(rows)} "
            f"({len(missing)} manquants, ex. {missing[:3]})"
        )

    acoustic_counts = Counter()
    for row in rows:
        ac = cache[row["sample_id"]]
        status = ac["acoustic_status"]
        acoustic_counts[status] += 1
        row["acoustic_status"] = status
        for src, dst in [
            ("pitch_mean_hz", "acoustic_pitch_mean_hz"),
            ("pitch_std_hz", "acoustic_pitch_std_hz"),
            ("pitch_median_hz", "acoustic_pitch_median_hz"),
            ("pitch_iqr_hz", "acoustic_pitch_iqr_hz"),
            ("voiced_ratio", "acoustic_voiced_ratio"),
            ("rms_dbfs", "acoustic_rms_dbfs"),
            ("peak_dbfs", "acoustic_peak_dbfs"),
            ("silence_ratio", "acoustic_silence_ratio"),
            ("clipping_ratio", "acoustic_clipping_ratio"),
            ("speaking_rate_wps", "acoustic_speaking_rate_wps"),
            ("word_count", "acoustic_word_count"),
        ]:
            row[dst] = ac[src]
        row["acoustic_method"] = METHOD
        conf, prov = confidence_for(row)
        row["speaker_metadata_confidence"] = conf
        row["speaker_metadata_provenance"] = prov

    new_columns = columns + ENRICH_COLUMNS
    write_csv(DATASET / "metadata.csv", rows, new_columns)

    # manifest.jsonl : conserve les champs existants, ajoute un bloc acoustique.
    with (DATASET / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    {
                        "sample_id": row["sample_id"],
                        "audio": row["audio_path"],
                        "audio_path": row["audio_path"],
                        "audio_sha256": row["audio_sha256"],
                        "text": row["text_tts"],
                        "text_original": row["text_original"],
                        "text_normalized": row["text_normalized"],
                        "duration": row["duration_seconds"],
                        "duration_seconds": float(row["duration_seconds"]),
                        "sample_rate": int(row["sample_rate"]),
                        "speaker_id": row["speaker_id"],
                        "speaker_group": row["speaker_group"],
                        "source": row["source"],
                        "source_url": row["source_url"],
                        "license": row["license"],
                        "license_status": row["license_status"],
                        "text_hash": row["text_hash"],
                        "validation_status": row["validation_status"],
                        "acoustic": {
                            "status": row["acoustic_status"],
                            "pitch_mean_hz": row["acoustic_pitch_mean_hz"],
                            "pitch_std_hz": row["acoustic_pitch_std_hz"],
                            "pitch_median_hz": row["acoustic_pitch_median_hz"],
                            "rms_dbfs": row["acoustic_rms_dbfs"],
                            "silence_ratio": row["acoustic_silence_ratio"],
                            "clipping_ratio": row["acoustic_clipping_ratio"],
                            "speaking_rate_wps": row["acoustic_speaking_rate_wps"],
                            "method": METHOD,
                        },
                        "speaker_metadata": {
                            "confidence": row["speaker_metadata_confidence"],
                            "provenance": row["speaker_metadata_provenance"],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Profils par speaker_group et par speaker_id.
    groups = sorted(aggregate(rows, lambda r: r["speaker_group"]), key=lambda r: r["speaker_group"])
    profiles = sorted(aggregate(rows, lambda r: r["speaker_id"]), key=lambda r: r["speaker_id"])
    groups_by_speaker = defaultdict(set)
    for row in rows:
        groups_by_speaker[row["speaker_id"]].add(row["speaker_group"])
    for profile in profiles:
        speaker_groups = groups_by_speaker[profile["speaker_id"]]
        profile["speaker_group"] = (
            next(iter(speaker_groups))
            if len(speaker_groups) == 1
            else f"multiple:{len(speaker_groups)}"
        )
        if profile["speaker_id"] == "unknown":
            # Aucune identite fournie : ne pas heriter de la provenance d'un
            # groupe video particulier.
            profile["source_speaker_id"] = "not_provided"
            profile["speaker_gender"] = "unknown"
            profile["speaker_age_range"] = "unknown"
            profile["speaker_region"] = "unknown"
            profile["speaker_accent"] = "unknown"
            profile["voice_characteristics"] = "unknown"
            profile["metadata_confidence"] = "not_provided"
            profile["metadata_provenance"] = (
                "no speaker identity in any contributing source; "
                "speaker_group values are video/clip keys only; "
                "acoustic aggregates are reported per group, not for this ID"
            )
            profile["verification_status"] = "not_verified"
            # `unknown` n'est pas un locuteur : ne pas publier une moyenne
            # acoustique qui laisserait croire a une personne unique.
            profile["voice_pitch_mean"] = ""
            profile["voice_pitch_std"] = ""
            profile["speaking_rate"] = ""
    write_csv(DATASET / "speaker_groups.csv", groups, PROFILE_COLUMNS)
    write_csv(DATASET / "speaker_profiles.csv", profiles, PROFILE_COLUMNS)

    # speakers.csv : conserve les 20 colonnes, ajoute les agregats.
    speakers, speaker_cols = read_csv(DATASET / "speakers.csv")
    by_id = {p["speaker_id"]: p for p in profiles}
    extra = [
        "speaker_group",
        "source",
        "source_speaker_id",
        "voice_pitch_mean",
        "voice_pitch_std",
        "speaking_rate",
        "metadata_confidence",
        "metadata_provenance",
        "verification_status",
        "acoustic_utterances",
        "acoustic_method",
    ]
    for speaker in speakers:
        p = by_id[speaker["speaker_id"]]
        group_count = len({r["speaker_group"] for r in rows if r["speaker_id"] == speaker["speaker_id"]})
        speaker["speaker_group"] = (
            p["speaker_group"] if group_count == 1 else f"multiple:{group_count}"
        )
        for key in extra[1:]:
            speaker[key] = p[key]
    write_csv(DATASET / "speakers.csv", speakers, speaker_cols + extra)

    # Statistiques.
    stats_path = DATASET / "statistics.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    conf_counts = Counter(r["speaker_metadata_confidence"] for r in rows)
    verif_counts = Counter(
        verification_for(r["speaker_metadata_confidence"]) for r in rows
    )
    pitched = [
        float(r["acoustic_pitch_median_hz"])
        for r in rows
        if r["acoustic_pitch_median_hz"] not in ("", None)
    ]
    rates = [
        float(r["acoustic_speaking_rate_wps"])
        for r in rows
        if r["acoustic_speaking_rate_wps"] not in ("", None)
    ]
    stats["num_columns"] = len(new_columns)
    stats["columns"] = new_columns
    stats["speaker_metadata"] = {
        "profiles": len(profiles),
        "speaker_groups": len(groups),
        "documented_speaker_ids": sum(1 for p in profiles if p["speaker_id"] != "unknown"),
        "unknown_speaker_id": "unknown",
        "rows_with_unknown_speaker": sum(1 for r in rows if r["speaker_id"] == "unknown"),
        "confidence_counts": dict(conf_counts.most_common()),
        "verification_counts": dict(verif_counts.most_common()),
    }
    stats["acoustics"] = {
        "analysed": acoustic_counts.get("ok", 0) + acoustic_counts.get("low_voiced", 0),
        "status_counts": dict(acoustic_counts.most_common()),
        "pitch_method": METHOD,
        "pitch_range_hz": [PITCH_FMIN, PITCH_FMAX],
        "window_ms": PITCH_WIN_MS,
        "hop_ms": PITCH_HOP_MS,
        "voicing_threshold": PITCH_VOICING_THRESHOLD,
        "silence_threshold_dbfs": SILENCE_THRESHOLD_DBFS,
        "pitch_median_hz": fmt(float(np.median(pitched))) if pitched else "",
        "speaking_rate_wps_median": fmt(float(np.median(rates)), 4) if rates else "",
    }
    stats["metadata_revision"] = "2026-12-01.speaker-enrichment.1"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Version.
    version_path = DATASET / "dataset_version.json"
    version = json.loads(version_path.read_text(encoding="utf-8"))
    version["metadata_revision"] = "2026-12-01.speaker-enrichment.1"
    version["num_columns"] = len(new_columns)
    version["speaker_metadata_enrichment"] = {
        "speaker_profiles": len(profiles),
        "speaker_group_profiles": len(groups),
        "acoustic_method": METHOD,
        "identity_inference_from_voice": False,
        "new_columns": ENRICH_COLUMNS,
        "column_descriptions": {c: COLUMN_DESCRIPTIONS[c] for c in ENRICH_COLUMNS},
    }
    version_path.write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")

    # Checksums.
    checksums = {}
    for name in [
        "metadata.csv",
        "speakers.csv",
        "speaker_profiles.csv",
        "speaker_groups.csv",
        "manifest.jsonl",
        "statistics.json",
        "dataset_version.json",
        "NOTICE.md",
    ]:
        checksums[f"outputs/tts_v2/{name}"] = sha256_file(DATASET / name)
    (DATASET / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "rows": len(rows),
        "columns": len(new_columns),
        "speaker_profiles": len(profiles),
        "speaker_groups": len(groups),
        "acoustic_status": dict(acoustic_counts),
        "confidence": dict(conf_counts),
        "checksums": len(checksums),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["acoustics", "merge", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.stage in ("acoustics", "all"):
        print(json.dumps(stage_acoustics(args.limit), ensure_ascii=False, indent=2))
    if args.stage in ("merge", "all"):
        print(json.dumps(stage_merge(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
