"""Extract L2-normalised ECAPA-TDNN speaker embeddings for the eligible scratch-tier recordings.

Pretrained model only (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0). Nothing is trained or fine-tuned.
Writes data/derived/speaker_embeddings/{embeddings.npy, embedding_index.csv} and reports/speaker_discovery/embedding_stats.json.
Usage: python scripts/extract_speaker_embeddings.py [--config configs/speaker_discovery.json]
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
INDEX_FIELDS = ["rec_id", "manifest_row", "audio_path", "source", "status", "reason", "duration_s", "emb_row"]


def load_config(path=None):
    return json.loads(Path(path or ROOT / "configs" / "speaker_discovery.json").read_text(encoding="utf-8"))


def check_wav(path, audio_cfg):
    """Header-only check. Returns (reason, duration_s); reason is None when the file is usable."""
    try:
        info = sf.info(str(path))
    except Exception:  # missing, truncated or not audio
        return "unreadable", None
    if info.channels != audio_cfg["channels"]:
        return "not_mono", None
    if info.samplerate != audio_cfg["sample_rate"]:
        return "wrong_sample_rate", None
    if info.subtype != audio_cfg["subtype"]:
        return "not_pcm16", None
    dur = info.frames / info.samplerate
    if dur < audio_cfg["min_duration_s"]:
        return "too_short", dur
    if dur > audio_cfg["max_duration_s"]:
        return "too_long", dur
    return None, dur


def load_wav(path):
    """Mono float32 in [-1, 1], DC offset removed. Raises on unreadable or non-finite audio."""
    x, _ = sf.read(str(path), dtype="float32")
    if not np.isfinite(x).all():
        raise ValueError("non_finite_samples")
    return x - x.mean()


def l2_normalize(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def make_encoder(cfg):
    """Load the pretrained model. Returns encode(list_of_waves) -> (n, 192) array."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    device = cfg["device"]
    torch.set_num_threads(os.cpu_count() or 1)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    local = ROOT / cfg["local_dir"]
    model = EncoderClassifier.from_hparams(source=str(local), savedir=str(local), run_opts={"device": device})

    def encode(waves):
        L = max(len(w) for w in waves)
        x = torch.zeros(len(waves), L)
        for i, w in enumerate(waves):
            x[i, : len(w)] = torch.from_numpy(w)
        rel = torch.tensor([len(w) / L for w in waves])
        with torch.no_grad():
            return model.encode_batch(x, rel).squeeze(1).cpu().numpy()

    encode.device = device
    return encode


def extract(entries, encode, batch_size, max_samples=float("inf")):
    """entries: dicts with rec_id, path, duration_s, reason (None when usable), manifest_row, audio_path, source.

    Returns (index_rows, raw_vectors). A failing batch is retried one file at a time so one bad file
    does not lose its neighbours.
    """
    index, vecs, batch = [], [], []

    def add_ok(e, v):
        if not np.isfinite(v).all():
            index.append(dict(e, status="failed", reason="non_finite_embedding", emb_row=""))
            return
        index.append(dict(e, status="ok", reason="", emb_row=len(vecs)))
        vecs.append(v)

    def flush():
        if not batch:
            return
        try:
            out = encode([w for _, w in batch])
            for (e, _), v in zip(batch, out):
                add_ok(e, v)
        except Exception:
            for e, w in batch:
                try:
                    add_ok(e, encode([w])[0])
                except Exception as err:
                    index.append(dict(e, status="failed", reason=f"encode_error:{type(err).__name__}", emb_row=""))
        batch.clear()

    usable = []
    for e in entries:
        if e["reason"] is not None:
            index.append(dict(e, status="rejected", emb_row=""))
        else:
            usable.append(e)
    # Sorted by duration so each batch pads to similar lengths (padding cost dominates otherwise).
    usable.sort(key=lambda e: float(e["duration_s"]))  # ascending, so each new clip is the longest in its batch
    for e in usable:
        try:
            wave = load_wav(e["path"])
        except Exception as err:
            index.append(dict(e, status="failed", reason=f"load_error:{type(err).__name__}", emb_row=""))
            continue
        # Padded size of the batch (longest clip x count) is capped: long batches exhausted RAM and segfaulted.
        if batch and (len(batch) + 1) * len(wave) > max_samples:
            flush()
        batch.append((e, wave))
        if len(batch) >= batch_size:
            flush()
    flush()
    vectors = np.stack(vecs) if vecs else np.zeros((0, 192), np.float32)
    return index, vectors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t0 = time.time()
    root = ROOT / cfg["input"]["audio_root"]
    with open(ROOT / cfg["input"]["manifest"], encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    entries = []
    for n, r in enumerate(rows):
        e = {"rec_id": r["id"], "manifest_row": n, "audio_path": r["audio_path"], "source": r["source"],
             "path": root / r["audio_path"], "reason": None, "duration_s": ""}
        if r["quality_status"] != cfg["input"]["eligible_quality_status"]:
            e["reason"] = f"not_eligible:{r['quality_status']}"
        else:
            e["reason"], dur = check_wav(e["path"], cfg["audio"])
            e["duration_s"] = round(dur, 3) if dur is not None else ""
        entries.append(e)

    encode = make_encoder(cfg["model"])
    t_model = time.time()
    index, raw = extract(entries, encode, cfg["model"]["batch_size"],
                         cfg["model"]["max_batch_seconds"] * cfg["audio"]["sample_rate"])
    vectors = l2_normalize(raw)

    out = ROOT / cfg["paths"]["embeddings"]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", vectors)
    with open(out / "embedding_index.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        for e in index:
            w.writerow({**e, "path": "", "emb_row": e["emb_row"]})

    by_status = {}
    reasons = {}
    for e in index:
        by_status[e["status"]] = by_status.get(e["status"], 0) + 1
        if e["reason"]:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    try:
        import psutil
        mem = psutil.Process().memory_info()
        peak_mb = round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1)
    except ImportError:
        peak_mb = None
    stats = {"manifest_rows": len(rows), "embedded_ok": by_status.get("ok", 0), "by_status": by_status,
             "reasons": reasons, "embedding_dim": int(vectors.shape[1]) if len(vectors) else 0,
             "model": cfg["model"]["source"], "licence": cfg["model"]["licence"], "device": encode.device,
             "seconds_model_load": round(t_model - t0, 1),
             "seconds_extraction": round(time.time() - t_model, 1),
             "peak_working_set_mb": peak_mb, "config": cfg["audio"]}
    rdir = ROOT / cfg["paths"]["reports"]
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "embedding_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("manifest_rows", "embedded_ok", "by_status", "reasons")}, indent=2))


if __name__ == "__main__":
    main()
