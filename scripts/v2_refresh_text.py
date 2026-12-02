#!/usr/bin/env python
"""Recalcule les champs texte de la release v2 avec le normaliseur courant.

A executer apres la construction et avant les splits. Met a jour
text_normalized, text_tts et text_hash, retire les doublons de texte exacts,
puis reecrit les fichiers de synthese.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from darija_tts.text.normalize import normalize_text  # noqa: E402
from v2_build_dataset import V2_COLUMNS, sha256_file  # noqa: E402

DATASET = ROOT / "outputs/tts_v2"


def main() -> int:
    with (DATASET / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    stats_path = DATASET / "statistics.json"
    old_stats = json.loads(stats_path.read_text(encoding="utf-8"))

    kept = []
    seen_text = {}
    dropped = Counter()
    for r in rows:
        nt = normalize_text(r["text_original"])
        r["text_normalized"] = nt.text_normalized
        r["text_tts"] = nt.text_tts
        r["text_hash"] = nt.text_key
        if nt.text_key in seen_text:
            dropped["duplicate_text_refresh"] += 1
            (DATASET / "audio" / f"{r['sample_id']}.wav").unlink(missing_ok=True)
            continue
        seen_text[nt.text_key] = r["sample_id"]
        kept.append(r)

    with (DATASET / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=V2_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in kept:
            w.writerow({k: r.get(k, "") for k in V2_COLUMNS})

    with (DATASET / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps({
                "sample_id": r["sample_id"],
                "audio": r["audio_path"],
                "audio_path": r["audio_path"],
                "audio_sha256": r["audio_sha256"],
                "text": r["text_tts"] or r["text_original"],
                "text_original": r["text_original"],
                "text_normalized": r["text_normalized"],
                "duration": r["duration_seconds"],
                "duration_seconds": float(r["duration_seconds"]),
                "sample_rate": 16000,
                "speaker_id": r["speaker_id"],
                "speaker_group": r["speaker_group"],
                "source": r["source"],
                "source_url": r["source_url"],
                "license": r["license"],
                "license_status": r["license_status"],
                "text_hash": r["text_hash"],
                "validation_status": r["validation_status"],
            }, ensure_ascii=False) + "\n")

    spk = {}
    for r in kept:
        sid = r["speaker_id"] or "unknown"
        s = spk.setdefault(sid, {
            "speaker_id": sid,
            "gender": r["speaker_gender"] or "unknown",
            "age_range": r["speaker_age_range"] or "unknown",
            "dialect_region": r["speaker_region"] or "unknown",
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
            if sid != "unknown" else "Speaker identity not provided by the source.",
        })
        s["num_utterances"] += 1
        s["total_duration"] += float(r["duration_seconds"])

    speaker_cols = [
        "speaker_id", "gender", "age_range", "dialect_region", "language",
        "voice_type", "speech_style", "recording_environment", "microphone",
        "sample_rate", "consent_status", "consent_reference", "consent_date",
        "consent_scope", "can_publish", "can_commercialize", "anonymize",
        "num_utterances", "total_duration", "notes",
    ]
    with (DATASET / "speakers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=speaker_cols, extrasaction="ignore")
        w.writeheader()
        for s in sorted(spk.values(), key=lambda x: (-x["num_utterances"], x["speaker_id"])):
            s["total_duration"] = round(s["total_duration"], 3)
            w.writerow(s)

    total_dur = sum(float(r["duration_seconds"]) for r in kept)
    identified = sorted(k for k in spk if k not in ("", "unknown"))
    dropped = Counter(old_stats.get("dropped_duplicates", {})) + dropped
    stats = {
        "version": old_stats["version"],
        "total_utterances": len(kept),
        "total_duration_seconds": round(total_dur, 2),
        "total_duration_hours": round(total_dur / 3600, 4),
        "num_speakers": len(spk),
        "num_identified_speakers": len(identified),
        "num_speaker_groups": len({r["speaker_group"] for r in kept}),
        "num_sources": len({r["source"] for r in kept}),
        "sources": dict(Counter(r["source"] for r in kept).most_common()),
        "source_hours": {
            k: round(sum(float(r["duration_seconds"]) for r in kept if r["source"] == k) / 3600, 4)
            for k in sorted({r["source"] for r in kept})
        },
        "speakers": {
            k: {
                "utterances": v["num_utterances"],
                "duration_hours": round(v["total_duration"] / 3600, 4),
            }
            for k, v in sorted(spk.items(), key=lambda kv: -kv[1]["num_utterances"])
        },
        "quality": dict(Counter(r["audio_quality"] for r in kept).most_common()),
        "validation_status": dict(Counter(r["validation_status"] for r in kept).most_common()),
        "dropped_duplicates": dict(dropped),
        "rejected_at_build": old_stats.get("rejected_at_build", {}),
        "materialization": old_stats.get("materialization", {}),
    }
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    version_path = DATASET / "dataset_version.json"
    version = json.loads(version_path.read_text(encoding="utf-8"))
    version["total_utterances"] = len(kept)
    version["total_duration_hours"] = round(total_dur / 3600, 4)
    version["num_speakers"] = len(spk)
    version["num_identified_speakers"] = len(identified)
    version["num_sources"] = stats["num_sources"]
    version_path.write_text(json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8")

    checksums = {}
    for name in ("metadata.csv", "speakers.csv", "manifest.jsonl", "statistics.json",
                 "dataset_version.json", "NOTICE.md"):
        checksums[f"outputs/tts_v2/{name}"] = sha256_file(DATASET / name)
    (DATASET / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "rows_before": len(rows),
        "rows_after": len(kept),
        "dropped_duplicate_text_refresh": dropped["duplicate_text_refresh"],
        "hours": round(total_dur / 3600, 4),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
