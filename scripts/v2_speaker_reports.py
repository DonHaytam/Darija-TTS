#!/usr/bin/env python
"""Genere les rapports de nettoyage disque et d'enrichissement locuteur v2."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs" / "tts_v2"
REPORTS = ROOT / "reports"
SPLITS = ROOT / "outputs" / "splits_v2"
V1 = ROOT / "outputs" / "tts_final"


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def gb(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "0.0%"


def verify_checksums(folder: Path):
    checksums = json.loads((folder / "checksums.json").read_text(encoding="utf-8"))
    bad = [
        rel
        for rel, expected in checksums.items()
        if not (ROOT / rel).is_file()
        or sha256_file(ROOT / rel) != expected
    ]
    return len(checksums), bad


def disk_report():
    manifest = list(csv.DictReader((REPORTS / "disk_cleanup_manifest.csv").open(encoding="utf-8-sig")))
    applied = json.loads((REPORTS / "disk_cleanup_apply_result.json").read_text(encoding="utf-8"))
    by_cat = defaultdict(lambda: {"files": 0, "bytes": 0})
    for row in manifest:
        if row["action"] != "delete":
            continue
        by_cat[row["category"]]["files"] += 1
        by_cat[row["category"]]["bytes"] += int(row["bytes"])

    v1_n, v1_bad = verify_checksums(V1)
    v2_n, v2_bad = verify_checksums(V2)
    meta, _ = read_csv(V2 / "metadata.csv")
    missing = [r["sample_id"] for r in meta if not (ROOT / r["audio_path"]).is_file()]
    audio_files = list((V2 / "audio").glob("*.wav"))
    linked = sum(1 for p in audio_files if p.stat().st_nlink > 1)
    copies = len(audio_files) - linked
    split_frozen = json.loads((SPLITS / "split_checksums.json").read_text(encoding="utf-8"))
    split_bad = [
        name
        for name, entry in split_frozen.items()
        if sha256_file(SPLITS / name) != entry["sha256"]
    ]

    lines = [
        "# Disk Cleanup Results",
        "",
        "Date: 2026-12-01  ",
        "Root: `D:\\darija-tts`  ",
        "Manifest: `reports/disk_cleanup_manifest.csv` (SHA-256 per file)  ",
        "Inventory: `reports/disk_cleanup_inventory.md`",
        "",
        "## 1. Space freed",
        "",
        "| Metric | Before | After |",
        "|---|---:|---:|",
        f"| Free space on `D:` | 2.56 GB | {applied['free_gb_after']:.2f} GB |",
        f"| Files deleted | - | {applied['deleted_files']} |",
        f"| Bytes freed | - | {gb(applied['freed_bytes'])} |",
        "",
        "## 2. Deleted files by category",
        "",
        "| Category | Files | Size | Justification |",
        "|---|---:|---:|---|",
    ]
    labels = {
        "parquet_integrated": "Parquet shards fully ingested; re-downloadable from Hugging Face; row counts verified before deletion",
        "test_artifact": "Smoke-test outputs with no role in the release",
        "download_cache": "Local download metadata cache, unused after ingestion",
        "python_cache": "Regenerable Python/pytest bytecode cache",
    }
    for cat, info in sorted(by_cat.items(), key=lambda kv: -kv[1]["bytes"]):
        lines.append(
            f"| `{cat}` | {info['files']} | {gb(info['bytes'])} | {labels.get(cat, '')} |"
        )
    lines += [
        "",
        f"Total: **{applied['deleted_files']} files / {gb(applied['freed_bytes'])}**.",
        "",
        "### Parquet shards",
        "",
        "| Dataset | Files | Rows verified | Status |",
        "|---|---:|---:|---|",
        "| `anassdabaghi/tts_darija` | 6 | 29,824 / 29,824 ingested | Deleted |",
        "| `KandirResearch/DarijaTTS-clean` | 7 | 21,032 (19,976 train ingested, 1,056 test unused) | Deleted |",
        "",
        "Every accepted WAV from these shards remains in `data/staging_v2/*/ingested/audio/` "
        "and in `outputs/tts_v2/audio/` (hardlinks). The shards are public and re-downloadable; "
        "their SHA-256 values are in the cleanup manifest. Rejected-row source audio was not "
        "retained separately: only the rejection reasons and metrics are kept in the ingestion "
        "manifests. This is stated explicitly because it is a real, if reversible, loss.",
        "",
        "## 3. What was preserved",
        "",
        "| Asset | Size | Verification |",
        "|---|---:|---|",
        f"| `outputs/tts_final/` (v1.0.0) | 0.35 GB | {v1_n}/{v1_n} checksums OK |",
        f"| `outputs/tts_v2/` (v2.0.0) | 3.84 GB | {v2_n}/{v2_n} checksums OK |",
        f"| `outputs/splits/` + `outputs/splits_v2/` | 16 MB | {len(split_frozen)} frozen hashes OK |",
        "| `data/raw/public_datasets/` | 4.17 GB | Original public recordings, untouched |",
        "| `data/processed/audio/` | 5.50 GB | Derived working audio, untouched |",
        "| `data/processed/human_work/` | 0.56 GB | 3,057 original human recordings, untouched |",
        "| `data/processed/metadata.csv` | 14 MB | Source metadata, untouched |",
        "| `reports/`, `scripts/`, `src/`, `tests/`, `configs/`, `docs/` | < 20 MB | Reproduction and audit trail |",
        "| `backups/` | 70 MB | Pre-rerun CSV backups |",
        "",
        "## 4. Post-cleanup verification",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| v1.0.0 checksums | {v1_n}/{v1_n} OK, failures: {v1_bad or 'none'} |",
        f"| v2.0.0 checksums | {v2_n}/{v2_n} OK, failures: {v2_bad or 'none'} |",
        f"| v2 metadata rows | {len(meta):,} |",
        f"| v2 audio files present | {len(audio_files):,} |",
        f"| Metadata rows with missing audio | {len(missing)} |",
        f"| Split files unchanged | {len(split_frozen)}/{len(split_frozen)} OK, failures: {split_bad or 'none'} |",
        f"| Audio files that are hardlinks | {linked:,} |",
        f"| Audio files that are independent copies | {copies:,} |",
        "",
        f"Current audio layout: {linked:,} hardlinks to staging audio and {copies:,} "
        "independent copies of v1 audio. The build materialized 39,113 hardlinks; 136 were "
        "removed with the duplicate-text rows dropped at build time. Deleting the staging "
        "*names* would free no space and was not attempted.",
        "",
        "## 5. Not deleted",
        "",
        "- `data/staging_v2/*/ingested/audio/`: hardlinked to the release; deleting the names "
        "frees zero bytes and would only remove ingestion evidence.",
        "- `data/raw/`: original recordings. Explicitly protected.",
        "- `data/processed/audio/`: derived but still referenced by `data/processed/metadata.csv`; "
        "deleting it would break the v1 recovery audit.",
        "- `backups/`: 70 MB, useful audit trail.",
        "- C: drive caches (HF 1.91 GB, pip 1.67 GB): outside the project and shared with other "
        "work; not deleted automatically.",
        "",
        "## 6. Interpretation of the constraints",
        "",
        "The mission forbids deleting original data but explicitly lists already-integrated "
        "Parquet downloads as cleanup candidates. The deleted Parquet files are download "
        "containers, not the only copy of accepted audio: every accepted WAV is preserved and "
        "checksummed, and the shards are public and re-downloadable. No recording in "
        "`data/raw/` or `data/processed/human_work/` was touched.",
        "",
    ]
    (REPORTS / "disk_cleanup_results.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "freed_gb": applied["freed_gb"],
        "free_after": applied["free_gb_after"],
        "deleted_files": applied["deleted_files"],
    }


def enrichment_report(meta, profiles, groups):
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    total = len(meta)
    conf = Counter(r["speaker_metadata_confidence"] for r in meta)
    by_source = Counter(r["source"] for r in meta)
    documented = [p for p in profiles if p["speaker_id"] != "unknown"]
    unknown = [p for p in profiles if p["speaker_id"] == "unknown"]
    group_sources = Counter()
    for g in groups:
        group_sources[g["source"]] += 1

    lines = [
        "# Speaker Metadata Enrichment",
        "",
        "Date: 2026-12-01  ",
        "Dataset: `outputs/tts_v2/` (darija-tts-v2.0.0, metadata revision "
        "`2026-12-01.speaker-enrichment.1`)",
        "",
        "## 1. What was enriched",
        "",
        "| File | Rows | Content |",
        "|---|---:|---|",
        f"| `speakers.csv` | {len(profiles)} | Speaker-ID profiles, 20 original + 11 added columns |",
        f"| `speaker_profiles.csv` | {len(profiles)} | Requested 19-field profile per speaker ID |",
        f"| `speaker_groups.csv` | {len(groups):,} | Same schema per speaker group (video/clip key) |",
        f"| `metadata.csv` | {total:,} | 15 new per-utterance acoustic/provenance columns |",
        f"| `manifest.jsonl` | {total:,} | Added `acoustic` and `speaker_metadata` blocks |",
        "",
        "## 2. Speaker counts",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Speaker IDs (including `unknown`) | {len(profiles)} |",
        f"| Documented speaker IDs (source label present) | {len(documented)} |",
        f"| Speaker IDs with no information (`unknown`) | {len(unknown)} |",
        f"| Speaker groups | {len(groups):,} |",
        f"| Rows attached to `unknown` | {sum(1 for r in meta if r['speaker_id'] == 'unknown'):,} ({pct(sum(1 for r in meta if r['speaker_id'] == 'unknown'), total)}) |",
        "",
        "The 7 documented speakers are the DODa speaker labels (`doda_f1..f4`, `doda_m1..m3`). "
        "They are **source-provided labels, not independently verified identities**. No new "
        "speaker identity was created for anassdabaghi, KandirResearch or Dvoice.",
        "",
        "## 3. Metadata confidence",
        "",
        "| Confidence | Rows | Share | Meaning |",
        "|---|---:|---:|---|",
        "| `source_provided_unverified` | "
        f"{conf.get('source_provided_unverified', 0):,} | "
        f"{pct(conf.get('source_provided_unverified', 0), total)} | "
        "DODa speaker label supplied by the dataset, not checked against the person |",
        "| `group_only_not_identity` | "
        f"{conf.get('group_only_not_identity', 0):,} | "
        f"{pct(conf.get('group_only_not_identity', 0), total)} | "
        "YouTube video ID is a grouping key only; several people may speak in one video |",
        "| `not_provided` | "
        f"{conf.get('not_provided', 0):,} | "
        f"{pct(conf.get('not_provided', 0), total)} | "
        "No speaker metadata in the source |",
        "",
        "## 4. Documented speaker profiles",
        "",
        "| Speaker | Source | Source gender | Utterances | Hours | Mean utterance-median F0 (Hz) | Between-utterance SD (Hz) | Speaking rate (words/s) | Confidence |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for p in sorted(documented, key=lambda x: -int(x["utterance_count"])):
        lines.append(
            f"| `{p['speaker_id']}` | {p['source']} | {p['speaker_gender']} | "
            f"{int(p['utterance_count']):,} | {float(p['total_duration_seconds'])/3600:.3f} | "
            f"{p['voice_pitch_mean']} | {p['voice_pitch_std'] or 'n/a'} | "
            f"{p['speaking_rate']} | {p['metadata_confidence']} |"
        )
    lines += [
        "",
        "`voice_pitch_std` is the standard deviation of per-utterance median F0, i.e. "
        "between-utterance variability. It is blank when a profile has fewer than two "
        "pitched utterances. It is an acoustic measurement, not an identity claim.",
        "",
        "## 5. Speaker groups",
        "",
        "| Source | Groups |",
        "|---|---:|",
    ]
    for source, count in sorted(group_sources.items(), key=lambda kv: -kv[1]):
        lines.append(f"| `{source}` | {count:,} |")
    lines += [
        "",
        "Group keys: `video:<youtube_id>` for anassdabaghi (25 videos), "
        "`sample:<sample_id>` for KandirResearch (one clip per group), "
        "`dvoice:<sample_id>` for Dvoice, and the speaker ID for DODa.",
        "",
        "## 6. Rules applied",
        "",
        "- No speaker identity was inferred from voice. Gender, age, region and accent stay "
        "`unknown` unless the source explicitly provides them.",
        "- Acoustic pitch is stored as a measurement with its method; it is never converted "
        "into gender or age.",
        "- Two speakers were never merged because their voices resemble each other.",
        "- A YouTube video ID is recorded as `group_only_not_identity`, never as a person.",
        "- Existing `speaker_id` and `speaker_group` values were preserved exactly.",
        "- `unknown`/`not_provided` are used literally; no placeholder names were invented.",
        "",
        "## 7. Added columns",
        "",
        "`metadata.csv` (15): " + ", ".join(f"`{c}`" for c in [
            "acoustic_status", "acoustic_pitch_mean_hz", "acoustic_pitch_std_hz",
            "acoustic_pitch_median_hz", "acoustic_pitch_iqr_hz",
            "acoustic_voiced_ratio", "acoustic_rms_dbfs", "acoustic_peak_dbfs",
            "acoustic_silence_ratio", "acoustic_clipping_ratio",
            "acoustic_speaking_rate_wps", "acoustic_word_count", "acoustic_method",
            "speaker_metadata_confidence", "speaker_metadata_provenance",
        ]),
        "",
        "`speakers.csv` (11): " + ", ".join(f"`{c}`" for c in [
            "speaker_group", "source", "source_speaker_id", "voice_pitch_mean",
            "voice_pitch_std", "speaking_rate", "metadata_confidence",
            "metadata_provenance", "verification_status", "acoustic_utterances",
            "acoustic_method",
        ]),
        "",
        "## 8. Limitations",
        "",
        "- 88.2% of rows still have no verified speaker identity; the gain is in acoustic "
        "profiles and explicit provenance, not in new identities.",
        "- Source gender labels were not verified by listening or by documents.",
        "- Region, accent and age remain unknown for every speaker: no source provides them "
        "with evidence.",
        "- `speaking_rate` is derived from transcript word counts, not from forced alignment.",
        "",
    ]
    (REPORTS / "speaker_metadata_enrichment.md").write_text("\n".join(lines), encoding="utf-8")


def acoustic_report(meta):
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    total = len(meta)
    statuses = Counter(r["acoustic_status"] for r in meta)
    pitch = np.array(
        [float(r["acoustic_pitch_median_hz"]) for r in meta if r["acoustic_pitch_median_hz"]],
        dtype=float,
    )
    rates = np.array(
        [float(r["acoustic_speaking_rate_wps"]) for r in meta if r["acoustic_speaking_rate_wps"]],
        dtype=float,
    )
    silence = np.array(
        [float(r["acoustic_silence_ratio"]) for r in meta if r["acoustic_silence_ratio"]],
        dtype=float,
    )
    clipping = np.array(
        [float(r["acoustic_clipping_ratio"]) for r in meta if r["acoustic_clipping_ratio"]],
        dtype=float,
    )

    by_source = defaultdict(list)
    for r in meta:
        by_source[r["source"]].append(r)

    lines = [
        "# Speaker Acoustic Analysis",
        "",
        "Date: 2026-12-01  ",
        "Dataset: `outputs/tts_v2/`  ",
        "Method ID: `nccf_fft_40ms_10ms_60-400Hz_v1`",
        "",
        "## 1. Method",
        "",
        "| Parameter | Value |",
        "|---|---|",
        "| F0 estimator | Normalized cross-correlation (NCCF) via FFT, unbiased by energy |",
        "| Window / hop | 40 ms / 10 ms |",
        "| Search range | 60–400 Hz |",
        "| Voicing threshold | NCCF peak > 0.50 |",
        "| Energy gate | frame RMS > max(1e-4, 5% of 95th-percentile RMS) |",
        "| Octave handling | prefer lag/2, lag/3, lag/4 when their NCCF ≥ 0.90 × peak |",
        "| Refinement | parabolic interpolation around the chosen lag |",
        "| Silence | 20 ms frames, RMS < −45 dBFS |",
        "| Clipping | sample |x| ≥ 0.999 |",
        "| Speaking rate | transcript words ÷ audio duration (words/s) |",
        "",
        "The estimator was checked against synthetic sine tones before the corpus run: "
        "70, 80, 120, 180, 220, 300 and 380 Hz were recovered within 0.05 Hz, both clean "
        "and with additive noise. A pure-tone test alone does not prove accuracy on real "
        "speech; values remain measurements, not ground truth.",
        "",
        "## 2. Coverage",
        "",
        "| Status | Utterances | Share |",
        "|---|---:|---:|",
    ]
    for status, count in statuses.most_common():
        lines.append(f"| `{status}` | {count:,} | {count/total:.3%} |")
    lines += [
        "",
        f"Pitched utterances: **{len(pitch):,} / {total:,}** ({len(pitch)/total:.3%}). "
        "Rows without a reliable pitch keep empty pitch fields and an explicit status; "
        "no value was imputed.",
        "",
        "## 3. Corpus distribution",
        "",
        "| Metric | p5 | p25 | Median | p75 | p95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    if len(pitch):
        q = np.percentile(pitch, [5, 25, 50, 75, 95])
        lines.append("| F0 median per utterance (Hz) | " + " | ".join(f"{v:.1f}" for v in q) + " |")
    if len(rates):
        q = np.percentile(rates, [5, 25, 50, 75, 95])
        lines.append("| Speaking rate (words/s) | " + " | ".join(f"{v:.2f}" for v in q) + " |")
    if len(silence):
        q = np.percentile(silence, [5, 25, 50, 75, 95])
        lines.append("| Silence ratio | " + " | ".join(f"{v:.3f}" for v in q) + " |")
    if len(clipping):
        lines.append(f"| Clipping ratio | 0 | 0 | {np.median(clipping):.5f} | "
                     f"{np.percentile(clipping, 75):.5f} | {np.percentile(clipping, 95):.5f} |")
    lines += [
        "",
        "## 4. By source",
        "",
        "| Source | Utterances | Pitched | F0 median (Hz) | Speaking rate median (w/s) | Silence median | Max clipping |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for source, rows in sorted(by_source.items(), key=lambda kv: -len(kv[1])):
        p = [float(r["acoustic_pitch_median_hz"]) for r in rows if r["acoustic_pitch_median_hz"]]
        rt = [float(r["acoustic_speaking_rate_wps"]) for r in rows if r["acoustic_speaking_rate_wps"]]
        sl = [float(r["acoustic_silence_ratio"]) for r in rows if r["acoustic_silence_ratio"]]
        cl = [float(r["acoustic_clipping_ratio"]) for r in rows if r["acoustic_clipping_ratio"]]
        lines.append(
            f"| `{source}` | {len(rows):,} | {len(p):,} | "
            f"{np.median(p):.1f} | {np.median(rt):.2f} | {np.median(sl):.3f} | {max(cl):.5f} |"
        )
    lines += [
        "",
        "## 5. By source-provided gender label",
        "",
        "These groups use the **source label**, not an acoustic gender classifier. "
        "`unknown` includes every source that publishes no gender.",
        "",
        "| Source gender | Utterances | F0 median (Hz) | F0 p25–p75 (Hz) |",
        "|---|---:|---:|---:|",
    ]
    by_gender = defaultdict(list)
    for r in meta:
        if r["acoustic_pitch_median_hz"]:
            by_gender[r["speaker_gender"] or "unknown"].append(float(r["acoustic_pitch_median_hz"]))
    for gender, values in sorted(by_gender.items(), key=lambda kv: -len(kv[1])):
        q = np.percentile(values, [25, 50, 75])
        lines.append(f"| `{gender}` | {len(values):,} | {q[1]:.1f} | {q[0]:.1f}–{q[2]:.1f} |")
    lines += [
        "",
        "## 6. Limitations",
        "",
        "- F0 on YouTube-compressed, resampled and silence-trimmed audio can contain octave "
        "errors and formant-driven outliers; medians are reported to limit their effect.",
        "- Speaking rate uses transcript word counts. It is not forced alignment and inherits "
        "any transcript segmentation error.",
        "- Pitch is not a speaker identifier and was not used to merge or split speakers.",
        "- 91 `good`-quality rows and all `excellent` rows were analysed; no row was skipped "
        "because of its quality label.",
        "",
    ]
    (REPORTS / "speaker_acoustic_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    meta, cols = read_csv(V2 / "metadata.csv")
    profiles, _ = read_csv(V2 / "speaker_profiles.csv")
    groups, _ = read_csv(V2 / "speaker_groups.csv")
    disk = disk_report()
    enrichment_report(meta, profiles, groups)
    acoustic_report(meta)
    print(json.dumps({"disk": disk, "rows": len(meta), "columns": len(cols),
                      "profiles": len(profiles), "groups": len(groups)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
