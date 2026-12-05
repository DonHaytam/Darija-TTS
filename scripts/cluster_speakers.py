"""Cluster the ECAPA embeddings into pseudo-speakers. These are estimated acoustic clusters, not verified speakers.

Methods compared: agglomerative (average linkage, cosine) at several thresholds, fitted on a seeded subset and
extended to every recording by nearest centroid; and HDBSCAN on PCA-reduced embeddings. Recordings that fall
below the threshold or the HDBSCAN probability stay `unassigned`. The method is chosen by a stated rule
(see selection in configs/speaker_discovery.json), not by hand.
Usage: python scripts/cluster_speakers.py
"""
import csv
import json
from pathlib import Path

import numpy as np

import extract_speaker_embeddings as E

ROOT = Path(__file__).resolve().parent.parent


def pseudo_ids(labels):
    """Stable ids: clusters ordered by size (largest first), ties by original label. -1 -> ''."""
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = sorted(zip(uniq, counts), key=lambda t: (-t[1], t[0]))
    name = {int(c): f"pseudo_speaker_{i:03d}" for i, (c, _) in enumerate(order, 1)}
    return [name.get(int(l), "") for l in labels]


def similarity_analysis(X, cfg, rng):
    """Pairwise cosine on a seeded subset, nearest neighbour for every recording, duplicate and threshold counts."""
    n = len(X)
    k = min(cfg["sample_size"], n)
    sub = X[rng.choice(n, k, replace=False)]
    S = sub @ sub.T
    off = S[~np.eye(k, dtype=bool)]
    nn = np.empty(n, np.float32)
    ch = cfg["nn_chunk"]
    for s in range(0, n, ch):
        M = X[s:s + ch] @ X.T
        M[np.arange(M.shape[0]), np.arange(s, s + M.shape[0])] = -1.0  # ignore self
        nn[s:s + ch] = M.max(1)
    return {"subset_size": k,
            "pairwise_percentiles_5_25_50_75_95_99": [round(float(v), 4) for v in np.percentile(off, [5, 25, 50, 75, 95, 99])],
            "nearest_neighbour_median": round(float(np.median(nn)), 4),
            "recordings_with_duplicate_like_neighbour": int((nn >= cfg["duplicate_threshold"]).sum()),
            "share_with_neighbour_above_threshold": {str(t): round(float((nn >= t).mean()), 4) for t in cfg["thresholds"]}}


def agglomerative(X, t, cfg, rng):
    """Fit average-linkage cosine clustering on a seeded subset, then label every recording by nearest centroid."""
    from sklearn.cluster import AgglomerativeClustering

    k = min(cfg["subset_size"], len(X))
    idx = rng.choice(len(X), k, replace=False)
    sub = X[idx]
    lab = AgglomerativeClustering(metric="cosine", linkage="average", distance_threshold=1 - t,
                                  n_clusters=None).fit_predict(sub)
    cents = []
    for c in np.unique(lab):
        m = sub[lab == c]
        if len(m) >= cfg["min_cluster_size"]:
            cen = m.mean(0)
            cents.append(cen / np.linalg.norm(cen))
    if not cents:
        return np.full(len(X), -1), np.zeros(len(X), np.float32)
    S = X @ np.array(cents).T
    best, conf = S.argmax(1), S.max(1)
    labels = np.where(conf >= t, best, -1)
    return labels, conf


def hdbscan(X, cfg, seed):
    from sklearn.cluster import HDBSCAN
    from sklearn.decomposition import PCA

    h = cfg["hdbscan"]
    Z = PCA(n_components=min(h["pca_dims"], X.shape[1]), random_state=seed).fit_transform(X)
    model = HDBSCAN(min_cluster_size=h["min_cluster_size"], min_samples=h["min_samples"]).fit(Z)
    ok = (model.labels_ >= 0) & (model.probabilities_ >= h["min_probability"])
    return np.where(ok, model.labels_, -1), np.where(ok, model.probabilities_, 0.0).astype(np.float32)


def evaluate(labels, X, cfg, rng):
    """Measured properties of one labelling. Within-cluster similarity uses sampled pairs."""
    uniq, counts = np.unique(labels[labels >= 0], return_counts=True)
    n_assigned = int((labels >= 0).sum())
    out = {"n_clusters": int(len(uniq)), "assigned": n_assigned,
           "assigned_fraction": round(n_assigned / len(labels), 4) if len(labels) else 0.0}
    if len(uniq) == 0:
        return out | {"median_within_similarity": None}
    within, cents = [], []
    for c in uniq:
        m = X[labels == c]
        cen = m.mean(0)
        cents.append(cen / np.linalg.norm(cen))
        k = min(len(m), cfg["pair_sample"])
        s = m[rng.choice(len(m), k, replace=False)]
        within.append(float((s @ s.T)[~np.eye(k, dtype=bool)].mean()) if k > 1 else 1.0)
    C = np.array(cents)
    B = C @ C.T
    np.fill_diagonal(B, -1.0)
    out |= {"median_within_similarity": round(float(np.median(within)), 4),
            "min_within_similarity": round(float(np.min(within)), 4),
            "max_between_centroid_similarity": round(float(B.max()), 4) if len(uniq) > 1 else None,
            "false_split_suspect_pairs": int((B >= cfg["merge_suspect_similarity"]).sum() // 2),
            "false_merge_suspect_clusters": int(sum(w < cfg["min_within_similarity_floor"] for w in within)),
            "clusters_below_min_size": int((counts < cfg["min_cluster_size"]).sum()),
            "size_min_median_max": [int(counts.min()), int(np.median(counts)), int(counts.max())]}
    return out


def select(candidates, min_within):
    """Eligible: at least 2 clusters and median within-cluster similarity >= min_within. Most recordings assigned wins."""
    ok = [c for c in candidates if c["n_clusters"] >= 2 and (c["median_within_similarity"] or 0) >= min_within]
    if not ok:
        return None
    return max(ok, key=lambda c: (c["assigned"], c["median_within_similarity"]))["name"]


def run_all(X, cfg, rng):
    """Every candidate labelling: name -> (labels, confidence). Shared with validate_speaker_clusters.py."""
    cc = cfg["clustering"]
    runs = {f"agglomerative_average_cosine_t{t}": agglomerative(X, t, cc, rng) for t in cc["agglomerative_thresholds"]}
    runs["hdbscan_pca50"] = hdbscan(X, cc, cfg["seed"])
    return runs


def main(config=None):
    cfg = E.load_config(config)
    rng = np.random.default_rng(cfg["seed"])
    X = np.load(ROOT / cfg["paths"]["embeddings"] / "embeddings.npy")
    index = list(csv.DictReader(open(ROOT / cfg["paths"]["embeddings"] / "embedding_index.csv", encoding="utf-8")))
    ok_rows = [r for r in index if r["status"] == "ok"]
    assert len(ok_rows) == len(X), "embedding_index and embeddings.npy disagree"

    cc = cfg["clustering"]
    sim = similarity_analysis(X, cfg["similarity"], rng)
    runs = run_all(X, cfg, rng)
    eval_cfg = dict(cfg["descriptions"], **cfg["selection"], min_cluster_size=cc["min_cluster_size"])
    evals = [dict(evaluate(lab, X, eval_cfg, rng), name=name) for name, (lab, _) in runs.items()]

    chosen = select(evals, cfg["selection"]["min_median_within_similarity"])
    out_dir = ROOT / cfg["paths"]["clusters"]
    out_dir.mkdir(parents=True, exist_ok=True)
    rdir = ROOT / cfg["paths"]["reports"]
    rdir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "cluster_labels.csv", "w", encoding="utf-8", newline="") as f:
        if chosen is None:
            # No method passed the rule: every recording is unassigned, so no speaker-level split is possible.
            labels, conf, method = np.full(len(X), -1), np.zeros(len(X)), "none"
        else:
            labels, conf = runs[chosen]
            method = chosen
        ids = pseudo_ids(labels)
        w = csv.writer(f)
        w.writerow(["rec_id", "emb_row", "pseudo_speaker_id", "assignment_status", "clustering_method", "confidence"])
        for r, pid, c in zip(ok_rows, ids, conf):
            status = "assigned" if pid else "unassigned"
            w.writerow([r["rec_id"], r["emb_row"], pid, status, method, round(float(c), 4)])

    sizes = {}
    for pid in ids:
        if pid:
            sizes[pid] = sizes.get(pid, 0) + 1
    with open(rdir / "cluster_distribution.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pseudo_speaker_id", "n_recordings"])
        for pid in sorted(sizes):
            w.writerow([pid, sizes[pid]])

    stats = {"seed": cfg["seed"], "embedded_recordings": int(len(X)), "similarity": sim,
             "candidates": evals, "selection_rule": {"min_median_within_similarity": cfg["selection"]["min_median_within_similarity"],
                                                    "min_clusters": 2, "pick": "most recordings assigned"},
             "chosen_method": chosen, "n_pseudo_speakers": len(sizes),
             "n_unassigned": int(sum(1 for p in ids if not p)),
             "note": "Clusters are estimated acoustic groups. Channel or recording-condition similarity can create them."}
    (rdir / "clustering_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"chosen": chosen, "pseudo_speakers": len(sizes), "unassigned": stats["n_unassigned"]}, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(ap.parse_args().config)
