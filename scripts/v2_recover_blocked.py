#!/usr/bin/env python
"""Réévaluation des 702 échantillons bloqués avec les critères v2.

Ne modifie aucun fichier source. Produit un manifeste de décision
(accepted/rejected) avec les métriques recalculées.
"""
from __future__ import annotations

import csv
import hashlib
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from darija_tts.audio.io import load_audio, to_mono  # noqa: E402
from darija_tts.audio.quality import analyze_array  # noqa: E402
from darija_tts.text.normalize import normalize_text  # noqa: E402

ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")

COLUMNS = [
    "sample_id", "source", "speaker_id", "audio_path", "text_original",
    "text_normalized", "text_tts", "duration_seconds", "sample_rate", "channels",
    "rms_dbfs", "peak_dbfs", "snr_db", "silence_ratio", "clipping_ratio",
    "audio_quality", "audio_quality_score", "audio_quality_flags",
    "arabic_ratio", "chars_per_sec", "text_hash", "audio_sha256",
    "status", "rejection_reason", "previous_flags",
]


def resolve_audio(path: str) -> Path:
    p = Path(path)
    if p.is_absolute() and p.exists():
        return p
    for base in (ROOT, ROOT / "data", Path("D:/darija-tts-data")):
        cand = base / path
        if cand.exists():
            return cand
    return p


def main() -> int:
    meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/processed/metadata.csv", encoding="utf-8-sig"))}
    blocked = list(csv.DictReader(open(ROOT / "reports/review_blocked.csv", encoding="utf-8-sig")))

    # Empreintes v1 pour éviter les doublons.
    seen_audio: Dict[str, str] = {}
    seen_text: Dict[Tuple[str, int], str] = {}
    v1 = list(csv.DictReader(open(ROOT / "outputs/tts_final/metadata.csv", encoding="utf-8-sig")))
    for r in v1:
        seen_text[(normalize_text(r["text_original"]).text_key, int(round(float(r["duration_seconds"]) * 10)))] = r["sample_id"]

    rows: List[Dict[str, Any]] = []
    reasons: Dict[str, int] = {}
    for item in blocked:
        sid = item["id"]
        src = meta.get(sid)
        if not src:
            rows.append({"sample_id": sid, "status": "rejected", "rejection_reason": "metadata_missing"})
            reasons["metadata_missing"] = reasons.get("metadata_missing", 0) + 1
            continue
        text = (src.get("text_original") or "").strip()
        ap = resolve_audio(src.get("audio_path", ""))
        try:
            data, sr = load_audio(ap)
            data = to_mono(data)
        except Exception as exc:
            rows.append({"sample_id": sid, "source": src.get("source"), "status": "rejected",
                         "rejection_reason": f"decode_error:{type(exc).__name__}", "previous_flags": src.get("review_flags")})
            reasons["decode_error"] = reasons.get("decode_error", 0) + 1
            continue

        q = analyze_array(data, sr, 1)
        dur = float(q.metrics.get("duration", 0.0))
        arabic = len(ARABIC_RE.findall(text))
        latin = len(LATIN_RE.findall(text))
        letters = arabic + latin
        ar_ratio = arabic / letters if letters else 0.0
        cps = len(text) / dur if dur else 0.0
        nt = normalize_text(text) if text else None
        text_hash = nt.text_key if nt else ""
        pcm_hash = hashlib.sha256(np.asarray(data, dtype="<f4").tobytes()).hexdigest()
        dur_key = int(round(dur * 10))

        reason = ""
        if src.get("source") == "adiren7_darija_stt":
            reason = "multi_speaker_overlap_source"
        elif not text:
            reason = "empty_text"
        elif dur < 0.6:
            reason = "too_short"
        elif dur > 15.0:
            reason = "too_long_for_export"
        elif q.worst_severity in ("error", "block"):
            reason = f"audio_{q.worst_severity}"
        elif q.score < 70:
            reason = "audio_quality_below_good"
        elif q.metrics.get("snr_db", 0) < 12.0:
            reason = "low_snr"
        elif q.metrics.get("silence_ratio", 0) > 0.45:
            reason = "excessive_silence"
        elif q.metrics.get("clipping_ratio", 0) > 0.005:
            reason = "clipping"
        elif ar_ratio < 0.5:
            reason = "not_arabic_script"
        elif not (2 <= cps <= 18.0):
            reason = "chars_per_sec_outlier"
        elif pcm_hash in seen_audio:
            reason = "duplicate_audio"
        elif text_hash and (text_hash, dur_key) in seen_text:
            reason = "duplicate_text_duration"

        status = "accepted" if not reason else "rejected"
        if status == "accepted":
            seen_audio[pcm_hash] = sid
            if text_hash:
                seen_text[(text_hash, dur_key)] = sid
        else:
            reasons[reason] = reasons.get(reason, 0) + 1

        rows.append({
            "sample_id": sid,
            "source": src.get("source"),
            "speaker_id": src.get("speaker_id"),
            "audio_path": str(ap),
            "text_original": text,
            "text_normalized": nt.text_normalized if nt else "",
            "text_tts": nt.text_tts if nt else "",
            "duration_seconds": round(dur, 4),
            "sample_rate": sr,
            "channels": 1,
            "rms_dbfs": q.metrics.get("rms_dbfs"),
            "peak_dbfs": q.metrics.get("peak_dbfs"),
            "snr_db": q.metrics.get("snr_db"),
            "silence_ratio": q.metrics.get("silence_ratio"),
            "clipping_ratio": q.metrics.get("clipping_ratio"),
            "audio_quality": q.label,
            "audio_quality_score": q.score,
            "audio_quality_flags": ";".join(q.flags),
            "arabic_ratio": round(ar_ratio, 4),
            "chars_per_sec": round(cps, 3),
            "text_hash": text_hash,
            "audio_sha256": pcm_hash,
            "status": status,
            "rejection_reason": reason,
            "previous_flags": src.get("review_flags", ""),
        })

    out = ROOT / "data/staging_v2/recovered"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})

    accepted = sum(1 for r in rows if r.get("status") == "accepted")
    summary = {
        "examined": len(rows),
        "accepted": accepted,
        "rejected": len(rows) - accepted,
        "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "manifest": str(out / "manifest.csv"),
    }
    import json
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
