#!/usr/bin/env python
"""Cree les splits v2 reproductibles (train/validation/test).

Politique :
  * les 7 locuteurs identifies conservent leur split v1.0.0 (comparabilite) ;
  * les autres groupes (video YouTube, clip, dvoice) sont repartis par source
    proportionnellement aux deficits restants, sans casser un groupe ;
  * aucun audio duplique ni texte duplique entre splits ;
  * les chevauchements sont mesures et documentes.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs/tts_v2"
SPLITS = ROOT / "outputs/splits_v2"
RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}


def load_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def group_rows(rows):
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        groups[r["speaker_group"] or f"sample:{r['sample_id']}"].append(r)
    return groups


def group_duration(recs) -> float:
    return sum(float(r["duration_seconds"]) for r in recs)


def v1_speaker_splits() -> Dict[str, str]:
    rows, _ = load_csv(ROOT / "outputs/tts_final/metadata.csv")
    mapping: Dict[str, str] = {}
    for r in rows:
        if r["speaker_id"] in ("", "unknown"):
            continue
        prev = mapping.setdefault(r["speaker_id"], r["dataset_split"])
        if prev != r["dataset_split"]:
            raise SystemExit(f"split v1 incoherent pour {r['speaker_id']}")
    return mapping


def main() -> int:
    rows, columns = load_csv(DATASET / "metadata.csv")
    total_duration = sum(float(r["duration_seconds"]) for r in rows)
    groups = group_rows(rows)
    v1_map = v1_speaker_splits()

    fixed: Dict[str, List[Dict[str, str]]] = {}
    free: Dict[str, List[Dict[str, str]]] = {}
    for name, recs in groups.items():
        spk = recs[0].get("speaker_id", "")
        if spk in v1_map:
            fixed[name] = recs
        else:
            free[name] = recs

    fixed_assign = {name: v1_map[recs[0]["speaker_id"]] for name, recs in fixed.items()}
    fixed_d = {k: 0.0 for k in RATIOS}
    for name, split in fixed_assign.items():
        fixed_d[split] += group_duration(fixed[name])
    free_duration = sum(group_duration(v) for v in free.values())
    targets = {k: total_duration * v for k, v in RATIOS.items()}
    deficits = {k: max(0.0, targets[k] - fixed_d[k]) for k in RATIOS}
    deficit_total = sum(deficits.values()) or 1.0
    proportions = {k: deficits[k] / deficit_total for k in RATIOS}

    # Repartition par source, du plus gros groupe au plus petit.
    by_source: Dict[str, List] = defaultdict(list)
    for name, recs in free.items():
        by_source[recs[0]["source"]].append((name, recs))

    assign: Dict[str, str] = {}
    for source in sorted(by_source):
        items = by_source[source]
        source_total = sum(group_duration(recs) for _, recs in items)
        src_targets = {k: source_total * proportions[k] for k in RATIOS}
        filled = {k: 0.0 for k in RATIOS}
        ordered = sorted(
            items,
            key=lambda kv: (-group_duration(kv[1]), hashlib.sha1(kv[0].encode()).hexdigest()),
        )
        for name, recs in ordered:
            d = group_duration(recs)
            split = max(
                RATIOS,
                key=lambda k: (src_targets[k] - filled[k], -list(RATIOS).index(k)),
            )
            assign[name] = split
            filled[split] += d

    assignment = {**fixed_assign, **assign}

    for group, recs in groups.items():
        s = assignment[group]
        for r in recs:
            r["dataset_split"] = s

    with (DATASET / "metadata.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})

    SPLITS.mkdir(parents=True, exist_ok=True)
    split_cols = [
        "sample_id", "speaker_id", "speaker_group", "source", "duration_seconds",
        "audio_path", "text_original", "audio_sha256", "text_hash",
        "validation_status",
    ]
    for split in RATIOS:
        subset = sorted(
            [r for r in rows if r["dataset_split"] == split],
            key=lambda r: r["sample_id"],
        )
        with (SPLITS / f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=split_cols, extrasaction="ignore")
            w.writeheader()
            for r in subset:
                w.writerow({k: r.get(k, "") for k in split_cols})

    def stats_for(split: str):
        subset = [r for r in rows if r["dataset_split"] == split]
        dur = sum(float(r["duration_seconds"]) for r in subset)
        return {
            "samples": len(subset),
            "hours": round(dur / 3600, 4),
            "sources": dict(Counter(r["source"] for r in subset).most_common()),
            "speakers": dict(Counter(r["speaker_id"] for r in subset).most_common()),
            "speaker_groups": len({r["speaker_group"] for r in subset}),
            "quality": dict(Counter(r["audio_quality"] for r in subset).most_common()),
        }

    split_stats = {s: stats_for(s) for s in RATIOS}

    ids = {s: {r["sample_id"] for r in rows if r["dataset_split"] == s} for s in RATIOS}
    groups_by_split = {
        s: {r["speaker_group"] for r in rows if r["dataset_split"] == s} for s in RATIOS
    }
    known_by_split = {
        s: {
            r["speaker_id"] for r in rows
            if r["dataset_split"] == s and r["speaker_id"] not in ("", "unknown")
        }
        for s in RATIOS
    }
    audio_by_split = {
        s: {r["audio_sha256"] for r in rows if r["dataset_split"] == s} for s in RATIOS
    }
    text_by_split = {
        s: {r["text_hash"] for r in rows if r["dataset_split"] == s and r["text_hash"]}
        for s in RATIOS
    }

    def pair_overlap(d):
        return sum(len(d[a] & d[b]) for a, b in itertools.combinations(RATIOS, 2))

    checks = {
        "sample_overlap": pair_overlap(ids),
        "speaker_group_overlap": pair_overlap(groups_by_split),
        "known_speaker_overlap": pair_overlap(known_by_split),
        "audio_sha256_overlap": pair_overlap(audio_by_split),
        "text_hash_overlap": pair_overlap(text_by_split),
        "total_samples": len(rows),
        "assigned_samples": sum(len(v) for v in ids.values()),
        "v1_speaker_assignment": {k: sorted(v) for k, v in known_by_split.items()},
        "known_speaker_split_preserved": {
            k: v1_map[k] for k in sorted(v1_map)
        },
    }

    report = {
        "strategy": (
            "v1 identified-speaker split preserved; remaining groups assigned "
            "per source proportionally to remaining split deficits"
        ),
        "ratios_target": RATIOS,
        "deficit_proportions": {k: round(v, 6) for k, v in proportions.items()},
        "total_duration_hours": round(total_duration / 3600, 4),
        "splits": split_stats,
        "checks": checks,
        "unknown_speaker_policy": (
            "Les locuteurs non identifies sont repartis au niveau groupe "
            "(video YouTube pour anassdabaghi, clip pour KandirResearch, "
            "echantillon pour dvoice). L'absence d'identite de locuteur ne permet "
            "pas de garantir une separation stricte par locuteur pour ces donnees."
        ),
    }
    (SPLITS / "split_statistics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats_path = DATASET / "statistics.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats["splits"] = split_stats
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    def sha_file(p: Path) -> str:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    checksums = {}
    for name in ("metadata.csv", "speakers.csv", "manifest.jsonl", "statistics.json",
                 "dataset_version.json", "NOTICE.md"):
        checksums[f"outputs/tts_v2/{name}"] = sha_file(DATASET / name)
    checksums["outputs/splits_v2/train.csv"] = sha_file(SPLITS / "train.csv")
    checksums["outputs/splits_v2/validation.csv"] = sha_file(SPLITS / "validation.csv")
    checksums["outputs/splits_v2/test.csv"] = sha_file(SPLITS / "test.csv")
    checksums["outputs/splits_v2/split_statistics.json"] = sha_file(SPLITS / "split_statistics.json")
    (DATASET / "checksums.json").write_text(
        json.dumps(checksums, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
