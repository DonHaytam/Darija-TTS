#!/usr/bin/env python
"""Prépare la file de transcription des enregistrements humains.

Ne transcrit rien automatiquement. Vérifie l'audio, calcule la durée,
rattache le consentement documenté et produit une file de revue stable.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from darija_tts.audio.io import load_audio, to_mono  # noqa: E402

COLUMNS = [
    "queue_id", "sample_id", "speaker_id", "audio_path", "duration_seconds",
    "sample_rate", "channels", "audio_readable", "consent_status",
    "can_publish", "can_commercialize", "transcription_status",
    "assigned_reviewer", "review_notes", "priority",
]


def resolve(path: str) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for base in (ROOT, ROOT / "data", Path("D:/darija-tts-data")):
        cand = base / path
        if cand.exists():
            return cand
    return p


def main() -> int:
    manifest = ROOT / "data/processed/human_work/manifest_validated.csv"
    consent_path = ROOT / "reports/phase3_oral_consent_tracking.csv"
    consent = {}
    if consent_path.exists():
        for r in csv.DictReader(open(consent_path, encoding="utf-8-sig")):
            consent[r["speaker_id"]] = r

    rows = list(csv.DictReader(open(manifest, encoding="utf-8-sig")))
    out_rows: List[Dict[str, Any]] = []
    speakers = defaultdict(lambda: {"files": 0, "readable": 0, "duration": 0.0})
    reasons = Counter()
    total_dur = 0.0

    for i, r in enumerate(rows, start=1):
        sid = r["id"]
        spk = r.get("speaker_id") or "unknown"
        ap = resolve(r.get("audio_path", ""))
        readable = True
        dur = 0.0
        sr = 0
        try:
            data, sr = load_audio(ap)
            data = to_mono(data)
            dur = data.size / sr if sr else 0.0
            if dur <= 0:
                readable = False
                reasons["empty_audio"] += 1
        except Exception as exc:
            readable = False
            reasons[f"decode_error:{type(exc).__name__}"] += 1

        c = consent.get(spk, {})
        consent_status = c.get("consent_status") or "unknown"
        can_publish = c.get("can_publish") or "unknown"
        can_commercialize = c.get("can_commercialize") or "unknown"
        # Un accord verbal non documenté ne suffit pas pour publier.
        if can_publish != "true":
            consent_status = "pending_documented_consent"

        priority = "high" if readable and dur >= 1.0 else "normal"
        out_rows.append({
            "queue_id": f"human_{i:05d}",
            "sample_id": sid,
            "speaker_id": spk,
            "audio_path": str(ap),
            "duration_seconds": round(dur, 4),
            "sample_rate": sr,
            "channels": 1,
            "audio_readable": str(readable).lower(),
            "consent_status": consent_status,
            "can_publish": can_publish,
            "can_commercialize": can_commercialize,
            "transcription_status": "pending_transcription",
            "assigned_reviewer": "",
            "review_notes": "",
            "priority": priority,
        })
        speakers[spk]["files"] += 1
        speakers[spk]["readable"] += int(readable)
        speakers[spk]["duration"] += dur
        total_dur += dur

    out_dir = ROOT / "data/staging_v2/human_queue"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "transcription_queue.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})

    summary = {
        "total_recordings": len(out_rows),
        "readable": sum(1 for r in out_rows if r["audio_readable"] == "true"),
        "unreadable": sum(1 for r in out_rows if r["audio_readable"] != "true"),
        "total_duration_hours": round(total_dur / 3600, 4),
        "num_speakers": len(speakers),
        "consent": dict(Counter(r["consent_status"] for r in out_rows)),
        "transcription": dict(Counter(r["transcription_status"] for r in out_rows)),
        "decode_errors": dict(reasons),
        "speakers": {
            k: {
                "files": v["files"],
                "readable": v["readable"],
                "duration_hours": round(v["duration"] / 3600, 4),
            }
            for k, v in sorted(speakers.items(), key=lambda kv: -kv[1]["files"])
        },
        "queue": str(out_dir / "transcription_queue.csv"),
        "note": "Aucune transcription automatique n'a été produite. Consentement documenté requis avant publication.",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
