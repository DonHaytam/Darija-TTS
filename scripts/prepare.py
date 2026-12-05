"""Phase 1 pipeline: validate audio, convert to 16 kHz mono PCM16 WAV, check quality,
detect duplicates, validate transcripts, write manifests, speaker-independent splits and stats.

Usage:
    python scripts/prepare.py --limit 20 --out data/sample --report-dir data/sample/reports   # smoke test
    python scripts/prepare.py                                                               # full run
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import random
import re
import subprocess
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
TARGET_SR = 16000
FIELDS = ["id", "audio_path", "text", "description", "speaker_id", "duration_s", "sample_rate",
          "original_sample_rate", "source", "license", "language", "dialect", "quality_status",
          "quality_notes", "split", "audio_sha256"]
# Invisible directional/format controls and BOM; removed. Nothing else is altered besides NFC and whitespace.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f﻿‎‏‪-‮]")


def load_audio(src):
    """Return (samples [n, channels] float32, sample_rate or None). ffmpeg is the fallback decoder."""
    try:
        return sf.read(io.BytesIO(src) if isinstance(src, bytes) else str(src),
                       dtype="float32", always_2d=True)
    except Exception:
        pass
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0" if isinstance(src, bytes) else str(src),
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"]
    proc = subprocess.run(cmd, input=src if isinstance(src, bytes) else b"", capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError("undecodable: " + proc.stderr.decode(errors="replace")[:200])
    return np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 1), None


def to_mono_16k(x, sr):
    mono = x.mean(axis=1, dtype=np.float64)
    if sr is not None and sr != TARGET_SR:
        f = Fraction(TARGET_SR, sr)
        mono = resample_poly(mono, f.numerator, f.denominator)
    return mono


def to_pcm16(mono):
    return np.clip(np.round(mono * 32768.0), -32768, 32767).astype("<i2")


def clean_text(raw):
    t = unicodedata.normalize("NFC", "" if raw is None else str(raw))
    return re.sub(r"\s+", " ", _CONTROL.sub("", t)).strip()


def check_text(t):
    """Return (rejections, flags) for a cleaned transcript."""
    if not t:
        return ["empty_transcript"], []
    if t.lower() in ("nan", "none", "null", "n/a"):  # missing-value artifacts from upstream exports
        return ["placeholder_transcript"], []
    if not any(unicodedata.category(c).startswith("L") for c in t):
        return [], ["no_letters"]
    return [], []


def check_audio(pcm, q):
    """Return (rejections, flags) for 16 kHz PCM16 samples."""
    if len(pcm) == 0:
        return ["empty_audio"], []
    x = pcm.astype(np.float64) / 32768.0
    rej, flags = [], []
    dur = len(x) / TARGET_SR
    if dur < q["min_duration_s"]:
        rej.append("too_short")
    if dur > q["max_duration_s"]:
        rej.append("too_long")
    if 20 * math.log10(max(math.sqrt(np.mean(x ** 2)), 1e-10)) < q["min_rms_dbfs"]:
        rej.append("silent")
    if np.mean(np.abs(x) >= 0.999) > q["max_clipping_ratio"]:
        flags.append("clipping")
    if np.mean(np.abs(x) < q["silence_threshold_linear"]) > q["max_silence_ratio"]:
        flags.append("mostly_silence")
    return rej, flags


def process_item(item, src, q, out_dir, seen):
    """Validate one utterance; write its WAV only if accepted. Returns the manifest row."""
    row = dict.fromkeys(FIELDS, "")
    row.update(id=item["id"], text=clean_text(item["text"]), speaker_id=item["speaker_id"],
               description=f"{item['dialect']} speech from {src['name']}", sample_rate=TARGET_SR,
               source=item["source"], license=src["license"], language=item["language"],
               dialect=item["dialect"])
    rej, flags = check_text(row["text"])
    try:
        x, sr = load_audio(item["audio"])
    except Exception:
        rej.append("unreadable_audio")
        return _finish(row, rej, flags, out_dir, item, None)
    row["original_sample_rate"] = sr or ""
    if not np.isfinite(x).all():
        rej.append("non_finite_samples")
        return _finish(row, rej, flags, out_dir, item, None)
    pcm = to_pcm16(to_mono_16k(x, sr))
    arej, aflags = check_audio(pcm, q)
    rej += arej
    flags += aflags
    row["duration_s"] = round(len(pcm) / TARGET_SR, 3)
    sha = hashlib.sha256(pcm.tobytes()).hexdigest()
    row["audio_sha256"] = sha
    if not rej and sha in seen:
        rej.append(f"duplicate_audio_of:{seen[sha]}")
    if not rej:
        seen[sha] = item["id"]
    return _finish(row, rej, flags, out_dir, item, pcm if not rej else None)


def _finish(row, rej, flags, out_dir, item, pcm):
    row["quality_status"] = "rejected" if rej else ("flagged" if flags else "pass")
    row["quality_notes"] = ";".join(rej + flags)
    if pcm is not None:
        rel = Path("audio") / item["group"] / f"{item['id']}.wav"
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_dir / rel, pcm, TARGET_SR, subtype="PCM_16")
        row["audio_path"] = rel.as_posix()
    return row


def speaker_for_row(ranges, i):
    """Speaker from the source card's row-index ranges (inclusive); '' when no range covers row i."""
    for lo, hi, spk in ranges:
        if lo <= i <= hi:
            return spk
    return ""


def _side_rows(src, side, raw_dir):
    """Yield (audio, transcript, speaker) for one side of one source."""
    if src.get("speaker_ranges"):  # speaker documented per row index by the source card, not guessed
        cols = [side["audio"], side["text"]]
        i = 0
        for p in sorted(raw_dir.rglob("*.parquet")):
            for batch in pq.ParquetFile(p).iter_batches(batch_size=64, columns=cols):
                for audio, text in zip(*(batch.column(c).to_pylist() for c in cols)):
                    yield (audio.get("bytes") or b""), text, speaker_for_row(src["speaker_ranges"], i)
                    i += 1
    elif "audio" in side:  # parquet; speaker column only when the side names one
        spk_col = side["speaker_field"]
        cols = [side["audio"], side["text"]] + ([spk_col] if spk_col else [])
        for p in sorted(raw_dir.rglob("*.parquet")):
            for batch in pq.ParquetFile(p).iter_batches(batch_size=64, columns=cols):
                for row in zip(*(batch.column(c).to_pylist() for c in cols)):
                    yield (row[0].get("bytes") or b""), row[1], (row[2] if spk_col else None)
    else:  # csv metadata, one or more files per side
        for name in side.get("metadata", ["metadata.csv"]):
            with open(raw_dir / name, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    yield raw_dir / r["file_name"], r[side.get("text_col", "transcript")], None


def iter_items(sid, src, raw_dir, limit):
    """Yield one dict per utterance and side. speaker_id is empty unless the source provides it."""
    for side in src["sides"]:
        for n, (audio, text, spk) in enumerate(itertools.islice(_side_rows(src, side, raw_dir), limit or None), 1):
            yield {"id": f"{sid}-{side['group']}-{n:06d}", "audio": audio, "text": text,
                   "speaker_id": str(spk).strip() if spk else "", "source": sid,
                   "group": side["group"], "language": side["language"], "dialect": side["dialect"]}


def assign_splits(rows, ratios, seed):
    """Every speaker goes to exactly one split. Rows without a speaker id get 'unassigned'."""
    usable = [r for r in rows if r["quality_status"] != "rejected"]
    counts = Counter(r["speaker_id"] for r in usable if r["speaker_id"])
    order = sorted(counts)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda s: -counts[s])  # largest speakers first, seeded order for ties
    total = sum(counts.values())
    got = dict.fromkeys(ratios, 0)
    owner = {}
    for spk in order:
        best = max(ratios, key=lambda n: ratios[n] * total - got[n])
        owner[spk] = best
        got[best] += counts[spk]
    for name in ratios:
        if name not in owner.values() and counts:
            raise ValueError(f"not enough speakers to fill split '{name}'")
    for r in rows:
        if r["quality_status"] == "rejected":
            r["split"] = ""
        else:
            r["split"] = owner.get(r["speaker_id"], "unassigned")


def stats_for(rows, group):
    """Verified counts for one language group."""
    kept = [r for r in rows if r["quality_status"] != "rejected"]
    reasons = Counter()
    for r in rows:
        for reason in r["quality_notes"].split(";"):
            if reason:
                reasons[reason.split(":")[0]] += 1
    out = {"rows_total": len(rows),
           "by_status": dict(Counter(r["quality_status"] for r in rows)),
           "rejection_and_flag_reasons": dict(reasons),
           "by_source": {}, "by_split": {},
           "hours_kept": round(sum(float(r["duration_s"]) for r in kept) / 3600, 3),
           "duplicate_transcripts_among_kept": sum(
               c for c in Counter(r["text"] for r in kept).values() if c > 1)}
    for s in sorted({r["source"] for r in rows}):
        sr = [r for r in rows if r["source"] == s]
        out["by_source"][s] = {"rows": len(sr),
                               "by_status": dict(Counter(r["quality_status"] for r in sr))}
    for sp in ["train", "validation", "test", "unassigned"]:
        srs = [r for r in kept if r["split"] == sp]
        if not srs and sp != "unassigned":
            out["by_split"][sp] = {"rows": 0, "hours": 0.0, "speakers": 0}
            continue
        if srs:
            out["by_split"][sp] = {"rows": len(srs),
                                   "hours": round(sum(float(r["duration_s"]) for r in srs) / 3600, 3),
                                   "speakers": len({r["speaker_id"] for r in srs if r["speaker_id"]})}
    return out


def write_csv(path, rows, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase1.json"))
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--report-dir", default=str(ROOT / "reports"))
    ap.add_argument("--limit", type=int, default=0, help="max utterances per source/side (0 = all)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out, raw = Path(args.out), Path(args.raw)
    seen = {}
    by_group = {}
    for sid, src in cfg["sources"].items():
        raw_dir = raw / sid
        if not raw_dir.exists():
            raise SystemExit(f"missing {raw_dir}; run scripts/download.py first")
        for item in iter_items(sid, src, raw_dir, args.limit):
            row = process_item(item, src, cfg["quality"], out, seen)
            by_group.setdefault(item["group"], []).append(row)
        print(f"[{sid}] processed")
    stats = {"generated_at_utc": datetime.now(timezone.utc).isoformat(), "args": vars(args), "groups": {}}
    for group, rows in by_group.items():
        assign_splits(rows, cfg["split"]["ratios"], cfg["split"]["seed"])
        mdir = out / "manifests" / group
        write_csv(mdir / "manifest.csv", rows)
        for sp in cfg["split"]["ratios"]:
            write_csv(mdir / f"{sp}.csv", [r for r in rows if r["split"] == sp])
        stats["groups"][group] = stats_for(rows, group)
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    rdir = Path(args.report_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(json.dumps({g: {"rows": s["rows_total"], "status": s["by_status"], "hours_kept": s["hours_kept"],
                          "splits": s["by_split"]} for g, s in stats["groups"].items()},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
