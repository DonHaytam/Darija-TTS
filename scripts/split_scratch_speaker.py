"""Speaker-group train/validation/test split for the scratch tier, compared with the recording-level hash split.

All recordings of one pseudo-speaker stay in one split (prepare.assign_splits). Unassigned recordings get
split 'unassigned' and are in no split. The speaker split is used only if the clustering passed the selection
rule and every split has a usable share of hours; otherwise the hash split is used and labelled recording-level.
Writes data/derived/speaker_clusters/manifests/darija/* and reports/speaker_discovery/split_stats.json.
Usage: python scripts/split_scratch_speaker.py
"""
import csv
import json
import random
from pathlib import Path

import numpy as np

import extract_speaker_embeddings as E
import prepare as P
import split_scratch as H

ROOT = Path(__file__).resolve().parent.parent


def speaker_split(rows, ratios, seed):
    """Sets rows[i]['split_speaker']. Rows without a pseudo-speaker get 'unassigned'."""
    tmp = [{"quality_status": "pass", "speaker_id": r["pseudo_speaker_id"], "split": ""} for r in rows]
    P.assign_splits(tmp, ratios, seed)
    for r, t in zip(rows, tmp):
        r["split_speaker"] = t["split"]


def hash_split(rows):
    """Recording-level fallback: the id-hash rule from split_scratch.py, sets rows[i]['split_hash']."""
    for r in rows:
        r["split_hash"] = H.bucket(r["id"])


def summarise(rows, key, emb_of, sample, seed):
    """Per-split counts, hours and speakers, plus measured leakage: how close held-out recordings are to training ones."""
    out = {}
    for sp in ("train", "validation", "test", "unassigned"):
        rs = [r for r in rows if r[key] == sp]
        out[sp] = {"recordings": len(rs), "hours": round(sum(float(r["duration_s"]) for r in rs) / 3600, 3),
                   "pseudo_speakers": len({r["pseudo_speaker_id"] for r in rs if r["pseudo_speaker_id"]})}
    train = [r for r in rows if r[key] == "train" and r["id"] in emb_of]
    T = np.stack([emb_of[r["id"]] for r in train]) if train else None
    rng = random.Random(seed)
    for sp in ("validation", "test"):
        held = [r for r in rows if r[key] == sp and r["id"] in emb_of]
        out[sp]["mean_top1_similarity_to_train"] = None
        if held and T is not None:
            pick = rng.sample(held, min(sample, len(held)))
            Q = np.stack([emb_of[r["id"]] for r in pick])
            out[sp]["mean_top1_similarity_to_train"] = round(float((Q @ T.T).max(1).mean()), 4)
    return out


def speaker_split_is_usable(stats, min_share):
    hours = {sp: stats[sp]["hours"] for sp in ("train", "validation", "test")}
    total = sum(hours.values())
    if total == 0:
        return False, "no assigned hours"
    shares = {sp: h / total for sp, h in hours.items()}
    if any(shares[sp] < min_share for sp in shares):
        return False, f"a split has share below {min_share}: " + json.dumps({k: round(v, 3) for k, v in shares.items()})
    return True, "all splits above minimum share"


def main(config=None):
    cfg = E.load_config(config)
    paths = cfg["paths"]
    rdir = ROOT / paths["reports"]
    rows = list(csv.DictReader(open(rdir / "speaker_assignments.csv", encoding="utf-8", newline="")))
    fields = list(rows[0].keys())
    eligible = [r for r in rows if r["embedding_status"] == "ok"]  # same dict objects as in rows

    emb_dir = ROOT / paths["embeddings"]
    X = np.load(emb_dir / "embeddings.npy")
    emb_of = {r["rec_id"]: X[int(r["emb_row"])] for r in csv.DictReader(open(emb_dir / "embedding_index.csv", encoding="utf-8"))
              if r["emb_row"]}

    speaker_split(eligible, cfg["split"]["ratios"], cfg["split"]["seed"])
    hash_split(eligible)
    for r in rows:
        r.setdefault("split_speaker", "")
        r.setdefault("split_hash", "")

    s_stats = summarise(eligible, "split_speaker", emb_of, cfg["split"]["leakage_sample"], cfg["split"]["seed"])
    h_stats = summarise(eligible, "split_hash", emb_of, cfg["split"]["leakage_sample"], cfg["split"]["seed"])
    clust = json.loads((rdir / "clustering_stats.json").read_text(encoding="utf-8"))
    usable, why = speaker_split_is_usable(s_stats, cfg["split"]["min_share_per_split"])
    if clust["chosen_method"] is None:
        usable, why = False, "clustering did not pass the selection rule"
    chosen = "speaker" if usable else "hash_recording_level"
    key = "split_speaker" if usable else "split_hash"
    for r in rows:
        r["split"] = r[key] if r["embedding_status"] == "ok" else ""

    out_dir = ROOT / paths["splits"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + ["split_speaker", "split_hash", "split"])
        w.writeheader()
        w.writerows(rows)
    for sp in ("train", "validation", "test"):
        with open(out_dir / f"{sp}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields + ["split_speaker", "split_hash", "split"])
            w.writeheader()
            w.writerows(r for r in rows if r["split"] == sp)

    # Self-checks: no pseudo-speaker in two splits; unassigned never in a split of the speaker strategy.
    seen = {}
    for r in rows:
        if r["split_speaker"] in ("train", "validation", "test") and r["pseudo_speaker_id"]:
            assert seen.setdefault(r["pseudo_speaker_id"], r["split_speaker"]) == r["split_speaker"], "speaker leak"
        if not r["pseudo_speaker_id"]:
            assert r["split_speaker"] in ("", "unassigned"), "unassigned recording in a speaker split"

    result = {"chosen_split_strategy": chosen, "reason": why,
              "meaning": "speaker = pseudo-speaker groups kept together (estimated, not verified); "
                         "hash_recording_level = recordings split by id hash, may share speakers across splits",
              "speaker_strategy": s_stats, "hash_strategy": h_stats,
              "leakage_metric": "mean top-1 cosine similarity of sampled held-out recordings to training recordings "
                                "(higher = more leakage risk)",
              "seed": cfg["split"]["seed"], "ratios": cfg["split"]["ratios"]}
    (rdir / "split_stats.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"chosen": chosen, "reason": why}, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)
