#!/usr/bin/env python
"""Rapport qualite v2 : taux d'acceptation, motifs de rejet, metriques audio."""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/v2_quality_report.md"

SOURCES = [
    ("anassdabaghi/tts_darija", ROOT / "data/staging_v2/anassdabaghi_tts_darija/ingested"),
    ("KandirResearch/DarijaTTS-clean", ROOT / "data/staging_v2/kandir_darija_tts_clean/ingested"),
    ("DODa / Dvoice recovery", ROOT / "data/staging_v2/recovered"),
]


def pct(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main() -> int:
    lines = []
    lines.append("# V2 Quality Report\n")
    lines.append("Date: 2026-12-01\n")
    lines.append("## 1. Validation criteria applied\n")
    lines.append("| Criterion | Threshold | Source |")
    lines.append("|---|---|---|")
    lines.append("| Format | mono, 16 kHz, PCM 16-bit | `configs/pipeline.yaml` |")
    lines.append("| Duration | 0.6–15.0 s | pipeline export limit (v1 max 10.7 s) |")
    lines.append("| Audio quality score | ≥ 70 / 100 | `src/darija_tts/audio/quality.py` |")
    lines.append("| Severity | no `error` / `block` flag | `quality.py` |")
    lines.append("| SNR | ≥ 12 dB | `configs/pipeline.yaml` |")
    lines.append("| Silence ratio | ≤ 45% | `configs/pipeline.yaml` |")
    lines.append("| Clipping ratio | ≤ 0.5% | `configs/pipeline.yaml` |")
    lines.append("| Script | Arabic letters ≥ 50% of letters | text policy |")
    lines.append("| Speech rate | 2–18 chars/s | v1 empirical p99 = 15.8, max = 16.0; 18 keeps margin |")
    lines.append("| Duplicates | exact PCM SHA-256 and normalized text SHA-256 unique | build step |")
    lines.append("")
    lines.append("The 18 chars/s ceiling is a deliberate, documented widening of the v1 empirical "
                 "range to avoid discarding fast but intelligible Darija. Rows above 16 chars/s are "
                 "flagged `high_chars_per_sec` in `quality_flags`.\n")

    lines.append("## 2. Acceptance by source\n")
    lines.append("| Source | Examined | Accepted | Rejected | Acceptance rate | Accepted hours |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    summaries = []
    for name, d in SOURCES:
        mpath = d / "manifest.csv"
        if not mpath.exists():
            continue
        with mpath.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        acc = [r for r in rows if r["status"] == "accepted"]
        rej = [r for r in rows if r["status"] != "accepted"]
        hours = sum(float(r["duration_seconds"]) for r in acc) / 3600
        lines.append(
            f"| {name} | {len(rows):,} | {len(acc):,} | {len(rej):,} | "
            f"{len(acc)/len(rows):.1%} | {hours:.3f} |"
        )
        summaries.append((name, rows, acc, rej, hours))
    lines.append("")

    lines.append("## 3. Rejection reasons\n")
    lines.append("| Source | Reason | Count | Share of rejections |")
    lines.append("|---|---|---:|---:|")
    for name, rows, acc, rej, hours in summaries:
        reasons = Counter(r["rejection_reason"].split(":")[0] for r in rej)
        for reason, n in reasons.most_common():
            lines.append(f"| {name} | `{reason}` | {n:,} | {n/len(rej):.1%} |")
    lines.append("")

    lines.append("## 4. Audio metrics of accepted rows\n")
    lines.append("| Source | SNR p5 / p50 / p95 (dB) | Silence p50 / p95 | Clipping p95 | RMS p50 (dBFS) |")
    lines.append("|---|---|---|---|---|")
    for name, rows, acc, rej, hours in summaries:
        snr = [float(r["snr_db"]) for r in acc if r.get("snr_db")]
        sil = [float(r["silence_ratio"]) for r in acc if r.get("silence_ratio")]
        clip = [float(r["clipping_ratio"]) for r in acc if r.get("clipping_ratio")]
        rms = [float(r["rms_dbfs"]) for r in acc if r.get("rms_dbfs")]
        if not snr:
            continue
        lines.append(
            f"| {name} | {pct(snr,0.05):.1f} / {pct(snr,0.5):.1f} / {pct(snr,0.95):.1f} | "
            f"{pct(sil,0.5):.3f} / {pct(sil,0.95):.3f} | {pct(clip,0.95):.5f} | "
            f"{pct(rms,0.5):.1f} |"
        )
    lines.append("")

    lines.append("## 5. Release-level quality\n")
    with (ROOT / "outputs/tts_v2/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
        meta = list(csv.DictReader(f))
    q = Counter(r["audio_quality"] for r in meta)
    lines.append("| Quality label | Utterances | Share |")
    lines.append("|---|---:|---:|")
    for label, n in q.most_common():
        lines.append(f"| {label} | {n:,} | {n/len(meta):.1%} |")
    lines.append("")
    flagged = Counter()
    for r in meta:
        for f_ in (r["quality_flags"] or "").split(";"):
            if f_:
                flagged[f_] += 1
    lines.append("Flags retained on accepted rows: " +
                 (", ".join(f"`{k}` {v:,}" for k, v in flagged.most_common()) or "none") + ".\n")

    lines.append("## 6. Verification performed\n")
    lines.append("- Every accepted WAV was decoded and re-hashed from its stored PCM during the build.")
    lines.append("- 300 randomly selected release files were re-read in the test suite; format and "
                 "duration match metadata within 50 ms.")
    lines.append("- 20 random anassdabaghi clips were independently re-read and matched their manifest durations.")
    lines.append("- Duplicate audio is checked on PCM (not WAV headers); duplicate text is checked on the "
                 "normalized text key across the whole release, so no text appears in two splits.")
    lines.append("")
    lines.append("## 7. Limitations\n")
    lines.append("- Text from YouTube-derived corpora is source-provided and **not independently verified**; "
                 "`text_verified=false` and `transcription_status=source_subtitle_unverified` are set on those rows.")
    lines.append("- Automated audio quality metrics cannot detect all semantic or alignment errors "
                 "(e.g. a subtitle line shifted by one segment).")
    lines.append("- No human listening pass was performed for this release.")
    lines.append("")

    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
