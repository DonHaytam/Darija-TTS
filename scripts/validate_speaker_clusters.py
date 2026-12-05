"""Score every clustering candidate against labelled speakers (ground truth from the manifest's speaker_id).

Metrics on the recordings a method assigns: coverage, purity, ARI; plus false merges (a cluster whose majority
speaker is below the purity floor) and false splits (a speaker with >= min_clips recordings spread over several
clusters). Unassigned recordings are excluded from purity and ARI and reported as coverage.
Usage: python scripts/validate_speaker_clusters.py --config <config>
"""
import argparse
import csv
import json
from collections import Counter

import numpy as np
from sklearn.metrics import adjusted_rand_score

import cluster_speakers as C
import extract_speaker_embeddings as E

ROOT = E.ROOT


def score(labels, truth, purity_floor=0.9, min_clips=5):
    m = labels >= 0
    out = {"coverage": round(float(m.mean()), 4), "n_clusters": int(len(set(labels[m])))}
    if not m.any():
        return out | {"purity": None, "ari": None, "false_merge_clusters": None, "false_split_speakers": None}
    lab, tru = labels[m], truth[m]
    purity_per_cluster = {}
    total = 0
    for c in set(lab):
        members = tru[lab == c]
        top = Counter(members).most_common(1)[0][1]
        purity_per_cluster[c] = top / len(members)
        total += top
    speakers = Counter(truth)
    split = 0
    for spk, n in speakers.items():
        if n < min_clips:
            continue
        clusters_hit = Counter(lab[tru == spk])
        if sum(1 for k, v in clusters_hit.items() if v >= min_clips) > 1:
            split += 1
    return out | {"purity": round(total / m.sum(), 4), "ari": round(float(adjusted_rand_score(tru, lab)), 4),
                  "false_merge_clusters": sum(1 for p in purity_per_cluster.values() if p < purity_floor),
                  "false_split_speakers": split}


def main(config=None):
    cfg = E.load_config(config)
    rng = np.random.default_rng(cfg["seed"])
    X = np.load(ROOT / cfg["paths"]["embeddings"] / "embeddings.npy")
    index = [r for r in csv.DictReader(open(ROOT / cfg["paths"]["embeddings"] / "embedding_index.csv", encoding="utf-8"))
             if r["status"] == "ok"]
    truth_of = {r["id"]: r["speaker_id"] for r in csv.DictReader(open(ROOT / cfg["input"]["manifest"], encoding="utf-8", newline=""))}
    truth = np.array([truth_of[r["rec_id"]] for r in index])
    results = {}
    for name, (labels, _) in C.run_all(X, cfg, rng).items():
        results[name] = score(labels, truth)
    out = {"recordings": int(len(X)), "true_speakers": int(len(set(truth))), "candidates": results,
           "note": "Ground truth = speaker_id in the validation manifest. Estimates on this set do not prove "
                   "reliability on the four sources, which have no speaker IDs."}
    rdir = ROOT / cfg["paths"]["reports"]
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "validation_vs_truth.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)
