"""Per-cluster measurements, descriptions and the quality report. Measured values only; no age, gender, identity or origin.

F0 is an autocorrelation estimate on voiced frames (no external pitch tracker). Speaking rate is characters per
second from the transcript, a proxy (not phonemes). Writes reports/speaker_discovery/*.
Usage: python scripts/speaker_quality_report.py
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf

import extract_speaker_embeddings as E

ROOT = Path(__file__).resolve().parent.parent


def f0_track(x, sr, d):
    """Voiced-frame F0 estimates in Hz from normalised autocorrelation. Silent or unvoiced frames are skipped."""
    frame, hop = int(d["f0_frame_s"] * sr), int(d["f0_hop_s"] * sr)
    lo, hi = int(sr / d["f0_max_hz"]), int(sr / d["f0_min_hz"])
    out = []
    for s in range(0, len(x) - frame - hi, hop):
        seg, seg_ext = x[s:s + frame], x[s:s + frame + hi]
        if np.sqrt(np.mean(seg ** 2)) < 0.01:
            continue
        ac = np.correlate(seg_ext, seg, "valid")  # ac[lag] for lag in 0..hi
        energy = np.convolve(seg_ext ** 2, np.ones(frame), "valid")
        r = ac / np.sqrt(energy * (ac[0] + 1e-12) + 1e-12)
        best = lo + int(np.argmax(r[lo:hi + 1]))
        if r[best] >= d["f0_voicing_threshold"]:
            out.append(sr / best)
    return out


def describe(pid, rows, stats):
    n = len(rows)
    hours = sum(r["dur"] for r in rows) / 3600
    f0 = stats["f0_all"]
    f0_txt = (f"median F0 {np.median(f0):.0f} Hz (5-95%: {np.percentile(f0, 5):.0f}-{np.percentile(f0, 95):.0f} Hz, "
              f"{len(f0)} voiced frames from {stats['clips_sampled']} clips)") if f0 else "F0 not reliable (no voiced frames)"
    return (f"{pid}: {n} recordings ({hours:.2f} h); {f0_txt}; speaking rate {stats['rate']:.1f} chars/s (median); "
            f"mean duration {np.mean([r['dur'] for r in rows]):.2f} s; within-cluster similarity {stats['within']:.3f}. "
            "Measured values only; not a claim that the recordings share one speaker.")


def main(config=None):
    cfg = E.load_config(config)
    d = cfg["descriptions"]
    rng = random.Random(cfg["seed"])
    root = ROOT / cfg["input"]["audio_root"]
    manifest = list(csv.DictReader(open(ROOT / cfg["input"]["manifest"], encoding="utf-8", newline="")))
    emb_dir = ROOT / cfg["paths"]["embeddings"]
    X = np.load(emb_dir / "embeddings.npy")
    index = {r["rec_id"]: r for r in csv.DictReader(open(emb_dir / "embedding_index.csv", encoding="utf-8"))}
    labels = {r["rec_id"]: r for r in csv.DictReader(open(ROOT / cfg["paths"]["clusters"] / "cluster_labels.csv", encoding="utf-8"))}
    rdir = ROOT / cfg["paths"]["reports"]
    chosen = json.loads((rdir / "clustering_stats.json").read_text(encoding="utf-8"))["chosen_method"]

    # Join every manifest row to its embedding status and cluster label. Metadata is kept unchanged.
    assign_fields = ["embedding_status", "embedding_reason", "pseudo_speaker_id", "assignment_status",
                     "clustering_method", "confidence"]
    by_cluster = {}
    assignments = []
    for r in manifest:
        ix = index.get(r["id"], {})
        lb = labels.get(r["id"], {})
        status = ix.get("status", "")
        row = dict(r, embedding_status=status, embedding_reason=ix.get("reason", ""),
                   pseudo_speaker_id=lb.get("pseudo_speaker_id", ""),
                   assignment_status=lb.get("assignment_status", "no_embedding"),
                   clustering_method=lb.get("clustering_method", chosen or "none"),
                   confidence=lb.get("confidence", ""))
        assignments.append(row)
        if lb.get("pseudo_speaker_id"):
            dur = float(ix["duration_s"]) if ix.get("duration_s") else float(r["duration_s"])
            by_cluster.setdefault(lb["pseudo_speaker_id"], []).append(
                {"dur": dur, "text": r["text"], "path": root / r["audio_path"], "emb_row": int(lb["emb_row"])})

    with open(rdir / "speaker_assignments.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()) + assign_fields)
        w.writeheader()
        w.writerows(assignments)

    descriptions, review = [], []
    for pid in sorted(by_cluster):
        rows = by_cluster[pid]
        sample = rng.sample(rows, min(d["f0_clips_per_cluster"], len(rows)))
        f0_all = []
        for r in sample:
            try:
                x, sr = sf.read(str(r["path"]), dtype="float32")
                f0_all += f0_track(x - x.mean(), sr, d)
            except Exception:
                continue  # unreadable clip: F0 uses only the clips that could be read
        emb = X[[r["emb_row"] for r in rows]]
        k = min(len(emb), 200)
        sub = emb[rng.sample(range(len(emb)), k)] if k < len(emb) else emb
        within = float((sub @ sub.T)[~np.eye(len(sub), dtype=bool)].mean()) if len(sub) > 1 else 1.0
        rate = np.median([len(r["text"]) / r["dur"] for r in rows if r["dur"] > 0])
        st = {"f0_all": f0_all, "clips_sampled": len(sample), "rate": rate, "within": within}
        descriptions.append({"pseudo_speaker_id": pid, "n_recordings": len(rows),
                             "hours": round(sum(r["dur"] for r in rows) / 3600, 3),
                             "median_f0_hz": round(float(np.median(f0_all)), 1) if f0_all else "",
                             "f0_p5_hz": round(float(np.percentile(f0_all, 5)), 1) if f0_all else "",
                             "f0_p95_hz": round(float(np.percentile(f0_all, 95)), 1) if f0_all else "",
                             "f0_voiced_frames": len(f0_all), "f0_clips_sampled": len(sample),
                             "speaking_rate_chars_per_s_median": round(float(rate), 2),
                             "mean_duration_s": round(float(np.mean([r["dur"] for r in rows])), 3),
                             "within_similarity": round(within, 4),
                             "description": describe(pid, rows, st)})
        for r in rng.sample(rows, min(d["manual_review_per_cluster"], len(rows))):
            review.append({"pseudo_speaker_id": pid, "audio_path": str(r["path"]), "text": r["text"]})

    with open(rdir / "speaker_descriptions.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(descriptions[0].keys()) if descriptions else ["pseudo_speaker_id"])
        w.writeheader()
        w.writerows(descriptions)
    with open(rdir / "manual_review_sample.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pseudo_speaker_id", "audio_path", "text"])
        w.writeheader()
        w.writerows(review)

    embed_stats = json.loads((rdir / "embedding_stats.json").read_text(encoding="utf-8"))
    cl_stats = json.loads((rdir / "clustering_stats.json").read_text(encoding="utf-8"))
    chosen_eval = next((c for c in cl_stats["candidates"] if c["name"] == chosen), {})
    quality = {"manifest_rows": len(manifest), "embedded_ok": embed_stats["embedded_ok"],
               "failed_or_rejected_by_status": embed_stats["by_status"],
               "n_pseudo_speakers": cl_stats["n_pseudo_speakers"], "n_unassigned": cl_stats["n_unassigned"],
               "chosen_method": chosen, "chosen_evaluation": chosen_eval,
               "cluster_sizes": sorted((len(v) for v in by_cluster.values()), reverse=True),
               "peak_working_set_mb": embed_stats["peak_working_set_mb"],
               "seconds_extraction": embed_stats["seconds_extraction"],
               "manual_review_note": "manual_review_sample.csv lists audio paths to listen to; this was not done automatically."}
    (rdir / "quality_report.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pseudo_speakers": len(descriptions), "chosen": chosen}, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)
