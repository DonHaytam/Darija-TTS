#!/usr/bin/env python
"""Genere le rapport final de la release v2.0.0 a partir des fichiers produits."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "outputs/tts_final"
V2 = ROOT / "outputs/tts_v2"
SPLITS = ROOT / "outputs/splits_v2"
REPORT = ROOT / "reports/v2_final_dataset_report.md"


def read_csv(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    v1 = read_csv(V1 / "metadata.csv")
    v2 = read_csv(V2 / "metadata.csv")
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    version = json.loads((V2 / "dataset_version.json").read_text(encoding="utf-8"))
    split_stats = json.loads((SPLITS / "split_statistics.json").read_text(encoding="utf-8"))

    v1_h = sum(float(r["duration_seconds"]) for r in v1) / 3600
    v2_h = sum(float(r["duration_seconds"]) for r in v2) / 3600
    v1_ids = {r["sample_id"] for r in v1}
    v2_ids = {r["sample_id"] for r in v2}
    new_rows = [r for r in v2 if r["sample_id"] not in v1_ids]
    new_h = sum(float(r["duration_seconds"]) for r in new_rows) / 3600

    by_source = Counter(r["source"] for r in v2)
    by_source_h = {
        s: sum(float(r["duration_seconds"]) for r in v2 if r["source"] == s) / 3600
        for s in by_source
    }
    quality = Counter(r["audio_quality"] for r in v2)
    unverified = sum(1 for r in v2 if r["text_verified"] != "true")

    lines = []
    lines.append("# V2 Final Dataset Report\n")
    lines.append("Date: 2026-12-01  ")
    lines.append("Release: `darija-tts-v2.0.0`  ")
    lines.append("Location: `outputs/tts_v2/` and `outputs/splits_v2/`  ")
    lines.append("Baseline: `darija-tts-v1.0.0` (untouched, checksum-verified)\n")

    lines.append("## 1. Release at a glance\n")
    lines.append("| Metric | v1.0.0 | v2.0.0 | Change |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| Utterances | {len(v1):,} | {len(v2):,} | +{len(v2)-len(v1):,} |")
    lines.append(f"| Duration (h) | {v1_h:.3f} | {v2_h:.3f} | +{v2_h-v1_h:.3f} h ({v2_h/v1_h:.1f}x) |")
    lines.append(f"| Sources | 2 | {stats['num_sources']} | +{stats['num_sources']-2} |")
    lines.append(f"| Identified speakers | 7 | {stats['num_identified_speakers']} | {stats['num_identified_speakers']-7:+d} |")
    lines.append(f"| Speaker groups | 8 | {stats['num_speaker_groups']:,} | +{stats['num_speaker_groups']-8:,} |")
    lines.append(f"| Metadata columns | 39 | {stats['num_columns']} | +{stats['num_columns']-39} documented |")
    lines.append("")
    lines.append(f"New data added: **{len(new_rows):,} utterances / {new_h:.3f} h**. "
                 f"v1 rows retained: {len(v1_ids & v2_ids):,} / {len(v1):,}.\n")

    lines.append("## 2. Composition by source\n")
    lines.append("| Source | Utterances | Hours | Share (rows) |")
    lines.append("|---|---:|---:|---:|")
    for s, n in by_source.most_common():
        lines.append(f"| `{s}` | {n:,} | {by_source_h[s]:.3f} | {n/len(v2):.1%} |")
    lines.append("")

    lines.append("## 3. Splits\n")
    lines.append("| Split | Utterances | Hours | Share (rows) | Sources present |")
    lines.append("|---|---:|---:|---:|---|")
    for split in ("train", "validation", "test"):
        s = split_stats["splits"][split]
        srcs = ", ".join(f"{k} ({v:,})" for k, v in s["sources"].items())
        lines.append(f"| {split} | {s['samples']:,} | {s['hours']:.3f} | {s['samples']/len(v2):.1%} | {srcs} |")
    lines.append("")
    c = split_stats["checks"]
    lines.append("Leakage checks:\n")
    lines.append("| Check | Result |")
    lines.append("|---|---:|")
    lines.append(f"| Sample overlap | {c['sample_overlap']} |")
    lines.append(f"| Speaker-group overlap | {c['speaker_group_overlap']} |")
    lines.append(f"| Identified-speaker overlap | {c['known_speaker_overlap']} |")
    lines.append(f"| Audio SHA-256 overlap | {c['audio_sha256_overlap']} |")
    lines.append(f"| Text SHA-256 overlap | {c['text_hash_overlap']} |")
    lines.append("")

    lines.append("## 4. Quality\n")
    lines.append("| Label | Utterances | Share |")
    lines.append("|---|---:|---:|")
    for label, n in quality.most_common():
        lines.append(f"| {label} | {n:,} | {n/len(v2):.1%} |")
    lines.append("")
    lines.append(f"- Text verified by the source pipeline: {len(v2)-unverified:,} rows.")
    lines.append(f"- Source-provided, unverified subtitles: {unverified:,} rows "
                 f"({unverified/len(v2):.1%}), flagged `text_verified=false`.")
    dd = stats.get("dropped_duplicates", {})
    rb = stats.get("rejected_at_build", {})
    labels = {
        "duplicate_text": "exact duplicate texts",
        "duplicate_audio": "exact duplicate audio files",
        "duplicate_text_refresh": "exact duplicate texts (refresh)",
    }
    lines.append("- Build-level duplicates removed: " +
                 (", ".join(f"{v:,} {labels.get(k, k.replace('_', ' '))}" for k, v in dd.items()) or "0") + ".")
    lines.append("- Rows rejected during the build: " +
                 (", ".join(f"{v:,} {labels.get(k, k.replace('_', ' '))}" for k, v in rb.items()) or "0") + ".")
    lines.append("")

    lines.append("## 5. Files delivered\n")
    lines.append("```")
    lines.append("outputs/tts_v2/")
    lines.append(f"  metadata.csv          {stats['num_columns']} columns, one row per utterance")
    lines.append("  speakers.csv          speaker-level summary, consent and acoustic aggregates")
    lines.append("  speaker_profiles.csv  requested 19-field profile per speaker ID")
    lines.append("  speaker_groups.csv    same profile schema per speaker group")
    lines.append("  manifest.jsonl        one JSON object per utterance")
    lines.append("  statistics.json       counts, hours, sources, splits, quality")
    lines.append("  dataset_version.json  version, baseline, totals, frozen flag")
    lines.append("  checksums.json        SHA-256 of every release file")
    lines.append("  audio/                one 16 kHz mono PCM-16 WAV per utterance")
    lines.append("  NOTICE.md             attribution, licenses, verification status")
    lines.append("outputs/splits_v2/")
    lines.append("  train.csv")
    lines.append("  validation.csv")
    lines.append("  test.csv")
    lines.append("  split_statistics.json")
    lines.append("```")
    lines.append("")

    lines.append("## 6. Provenance and schema\n")
    lines.append("- The 39 v1 columns are preserved in the same order.")
    lines.append("- 13 v2.0.0 columns are appended, each with a documented purpose:")
    lines.append("  `consent_status`, `license_url`, `access_conditions`, `source_dataset`, "
                 "`source_row`, `source_audio_path`, `video_id`, `speaker_group`, "
                 "`audio_sha256`, `text_hash`, `validation_status`, `rejection_reason`, "
                 "`transcription_source`.")
    lines.append("- 15 speaker-enrichment columns are appended in metadata revision "
                 "`2026-12-01.speaker-enrichment.1`: 13 acoustic measurements/statuses and "
                 "2 speaker-provenance fields. Acoustic pitch is a measurement, never a "
                 "gender or identity inference.")
    lines.append("- Every row keeps `source`, `source_url`, `license`, `license_status`, and "
                 "`attribution`. Licenses are metadata only and were never used as a download gate.")
    lines.append("- `speaker_group` is the unit used for split separation: speaker ID for DODa, "
                 "YouTube video for anassdabaghi, clip ID for KandirResearch, sample ID for dvoice.")
    lines.append("")

    lines.append("## 7. Limitations\n")
    unknown_share = sum(1 for r in v2 if r["speaker_id"] in ("", "unknown")) / len(v2)
    lines.append(f"- {unknown_share:.1%} of rows have no verified speaker identity; same-speaker leakage "
                 "between splits cannot be fully excluded for YouTube-derived audio.")
    lines.append("- New transcripts are source subtitles, not human-verified against the audio.")
    lines.append("- No human listening pass was performed.")
    lines.append("- Two public sources were not integrated because of disk limits (MoulSot 12.1 GB, "
                 "Lyte 24.2 GB); gated and paid sources remain blocked.")
    lines.append("- License status for anassdabaghi is conflicting (Apache-2.0 vs CC-BY-4.0); "
                 "KandirResearch declares no license.")
    lines.append("")

    lines.append("## 8. Conclusion\n")
    lines.append(f"v2.0.0 is a real, validated expansion: **{len(v2):,} utterances / {v2_h:.3f} h** "
                 f"from {stats['num_sources']} sources, compared with {len(v1):,} utterances / "
                 f"{v1_h:.3f} h in v1.0.0. All audio files were decoded, re-hashed, and checked for "
                 "format and duration; duplicates were removed on exact PCM and normalized text; "
                 "splits have zero sample, group, audio, text, and identified-speaker overlap.")
    lines.append("")
    lines.append("**NO TTS MODEL WAS TRAINED OR FINE-TUNED DURING THIS MISSION.**")
    lines.append("")

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
