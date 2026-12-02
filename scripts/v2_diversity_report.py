#!/usr/bin/env python
"""Analyse de diversite et d'equilibre de la release v2.0.0."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs/tts_v2"
SPLITS = ROOT / "outputs/splits_v2"
REPORT = ROOT / "reports/v2_diversity_and_balance_report.md"

BINS = [(0.6, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 8.0), (8.0, 15.01)]


def pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(x, n=2):
    return f"{x:.{n}f}"


def main() -> int:
    with (V2 / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    split_stats = json.loads((SPLITS / "split_statistics.json").read_text(encoding="utf-8"))

    total_h = sum(float(r["duration_seconds"]) for r in rows) / 3600
    sources = sorted({r["source"] for r in rows})

    # Source x split
    sx = defaultdict(Counter)
    for r in rows:
        sx[r["source"]][r["dataset_split"]] += 1

    lines = []
    lines.append("# V2 Diversity and Balance Report\n")
    lines.append("Date: 2026-12-01  ")
    lines.append("Dataset: `outputs/tts_v2/` (darija-tts-v2.0.0)\n")
    lines.append("## 1. Overall composition\n")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Utterances | {len(rows):,} |")
    lines.append(f"| Duration | {fmt(total_h, 3)} h |")
    lines.append(f"| Sources | {len(sources)} |")
    lines.append(f"| Speaker IDs (including `unknown`) | {stats['num_speakers']} |")
    lines.append(f"| Identified speaker IDs | {stats['num_identified_speakers']} |")
    lines.append(f"| Speaker groups (video/sample-level) | {stats['num_speaker_groups']:,} |")
    lines.append("")

    lines.append("## 2. Sources\n")
    lines.append("| Source | Utterances | Hours | Share (rows) | Median duration (s) | Identified speakers |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for s in sources:
        sub = [r for r in rows if r["source"] == s]
        durs = [float(r["duration_seconds"]) for r in sub]
        spk = {r["speaker_id"] for r in sub if r["speaker_id"] not in ("", "unknown")}
        lines.append(
            f"| `{s}` | {len(sub):,} | {fmt(sum(durs)/3600, 3)} | "
            f"{len(sub)/len(rows):.1%} | {fmt(statistics.median(durs))} | {len(spk)} |"
        )
    lines.append("")

    lines.append("## 3. Source x split\n")
    lines.append("| Source | Train | Validation | Test |")
    lines.append("|---|---:|---:|---:|")
    for s in sources:
        lines.append(
            f"| `{s}` | {sx[s]['train']:,} | {sx[s]['validation']:,} | {sx[s]['test']:,} |"
        )
    lines.append("")

    lines.append("## 4. Speakers\n")
    lines.append("| Speaker ID | Utterances | Hours | Share of rows | Gender |")
    lines.append("|---|---:|---:|---:|---|")
    by_spk = defaultdict(list)
    for r in rows:
        by_spk[r["speaker_id"] or "unknown"].append(r)
    for spk, sub in sorted(by_spk.items(), key=lambda kv: -len(kv[1])):
        durs = [float(r["duration_seconds"]) for r in sub]
        gender = sub[0]["speaker_gender"] or "unknown"
        lines.append(
            f"| `{spk}` | {len(sub):,} | {fmt(sum(durs)/3600, 3)} | "
            f"{len(sub)/len(rows):.1%} | {gender} |"
        )
    lines.append("")
    lines.append(
        "Speaker IDs come from the source metadata (DODa/Dvoice). YouTube-sourced "
        "corpora (anassdabaghi, KandirResearch) provide no verified speaker identity; "
        "their rows are labelled `unknown` and grouped by source video or clip for "
        "split separation.\n"
    )

    lines.append("## 5. Duration distribution\n")
    header = "| Range (s) | " + " | ".join(sources) + " | All |"
    sep = "|---|" + "---:|" * len(sources) + "---:|"
    lines.append(header)
    lines.append(sep)
    for lo, hi in BINS:
        cells = []
        for s in sources:
            n = sum(1 for r in rows if r["source"] == s and lo <= float(r["duration_seconds"]) < hi)
            cells.append(f"{n:,}")
        n_all = sum(1 for r in rows if lo <= float(r["duration_seconds"]) < hi)
        label = f"{lo:g}–{hi:g}" if hi <= 15 else f"{lo:g}–15"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {n_all:,} |")
    lines.append("")

    durs = [float(r["duration_seconds"]) for r in rows]
    cps = [len(r["text_original"]) / float(r["duration_seconds"]) for r in rows]
    chars = [len(r["text_original"]) for r in rows]
    lines.append("## 6. Duration and text-rate percentiles\n")
    lines.append("| Metric | p1 | p5 | p50 | p95 | p99 | Max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| Duration (s) | {fmt(pct(durs,0.01))} | {fmt(pct(durs,0.05))} | "
        f"{fmt(pct(durs,0.5))} | {fmt(pct(durs,0.95))} | {fmt(pct(durs,0.99))} | {fmt(max(durs))} |"
    )
    lines.append(
        f"| Characters per second | {fmt(pct(cps,0.01))} | {fmt(pct(cps,0.05))} | "
        f"{fmt(pct(cps,0.5))} | {fmt(pct(cps,0.95))} | {fmt(pct(cps,0.99))} | {fmt(max(cps))} |"
    )
    lines.append(
        f"| Characters per utterance | {fmt(pct(chars,0.01),0)} | {fmt(pct(chars,0.05),0)} | "
        f"{fmt(pct(chars,0.5),0)} | {fmt(pct(chars,0.95),0)} | {fmt(pct(chars,0.99),0)} | {max(chars)} |"
    )
    lines.append("")

    lines.append("## 7. Split balance\n")
    lines.append("| Split | Utterances | Hours | Share (rows) | Share (hours) | Speaker groups | Identified speakers |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for split in ("train", "validation", "test"):
        s = split_stats["splits"][split]
        lines.append(
            f"| {split} | {s['samples']:,} | {s['hours']:.3f} | "
            f"{s['samples']/len(rows):.1%} | {s['hours']/total_h:.1%} | "
            f"{s['speaker_groups']:,} | {len([k for k in s['speakers'] if k not in ('', 'unknown')])} |"
        )
    lines.append("")
    lines.append(
        f"Split checks: sample overlap = {split_stats['checks']['sample_overlap']}, "
        f"speaker-group overlap = {split_stats['checks']['speaker_group_overlap']}, "
        f"audio-hash overlap = {split_stats['checks']['audio_sha256_overlap']}, "
        f"text-hash overlap = {split_stats['checks']['text_hash_overlap']}, "
        f"known-speaker overlap = {split_stats['checks']['known_speaker_overlap']}.\n"
    )

    lines.append("## 8. Gender and metadata coverage\n")
    gender = Counter()
    for r in rows:
        if r["speaker_id"] not in ("", "unknown"):
            gender[r["speaker_gender"] or "unknown"] += 1
    lines.append("| Group | Utterances | Share |")
    lines.append("|---|---:|---:|")
    for g, n in gender.most_common():
        lines.append(f"| Identified — {g} | {n:,} | {n/len(rows):.1%} |")
    unknown_n = sum(1 for r in rows if r["speaker_id"] in ("", "unknown"))
    lines.append(f"| Speaker identity not provided | {unknown_n:,} | {unknown_n/len(rows):.1%} |")
    lines.append("")

    lines.append("## 9. Assessment\n")
    lines.append(f"- The corpus grew from 4,745 utterances / 3.211 h (v1) to "
                 f"{len(rows):,} utterances / {fmt(total_h,3)} h (v2), a "
                 f"{total_h/3.211:.1f}x duration increase.")
    lines.append(f"- {len(sources)} sources are represented; the largest source accounts for "
                 f"{max(len([r for r in rows if r['source']==s]) for s in sources)/len(rows):.1%} of rows.")
    lines.append(f"- {unknown_n/len(rows):.1%} of rows have no verified speaker identity. This is the main "
                 "diversity limitation: the added public corpora are YouTube-derived and do not publish "
                 "speaker labels.")
    lines.append("- Duration coverage is concentrated in the 1–5 s range, which matches TTS training needs; "
                 "there are no clips above 15 s.")
    lines.append("- Text-rate outliers above 16 chars/s are retained only up to 18 chars/s and flagged; "
                 "the v1 empirical maximum was 16.0 chars/s.")
    lines.append("")

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nWrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
