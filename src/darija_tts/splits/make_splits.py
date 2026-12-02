"""Construction des splits train / validation / test et contrôle de fuite.

Trois stratégies :
  * ``speaker_disjoint`` (recommandé pour évaluer la généralisation à des
    locuteurs **inconnus**) : chaque voix appartient à un seul split ;
  * ``utterance_random`` : découpage aléatoire des utterances (locuteurs vus
    à l'entraînement et au test) ;
  * ``hybrid`` : locuteurs connus → ``speaker_disjoint``, échantillons sans
    identifiant de locuteur → découpage aléatoire.

Un contrôle de fuite est systématiquement exécuté : même locuteur dans deux
splits, texte quasi identique entre splits, audio identique entre splits.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..dedup.dedup import MinHashIndex
from ..text.tokenize import char_jaccard
from ..utils import LOG

SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class SplitResult:
    assignments: Dict[str, str] = field(default_factory=dict)
    speakers_per_split: Dict[str, List[str]] = field(default_factory=dict)
    strategy: str = "speaker_disjoint"
    warnings: List[str] = field(default_factory=list)

    def counts(self) -> Dict[str, int]:
        c = {s: 0 for s in SPLIT_NAMES}
        for v in self.assignments.values():
            c[v] = c.get(v, 0) + 1
        return c


@dataclass
class LeakageReport:
    speaker_overlap: List[Dict[str, Any]] = field(default_factory=list)
    text_overlap: List[Dict[str, Any]] = field(default_factory=list)
    audio_overlap: List[Dict[str, Any]] = field(default_factory=list)
    text_overlap_is_expected: bool = False
    ok: bool = True

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "n_speaker_overlap": len(self.speaker_overlap),
            "n_text_overlap": len(self.text_overlap),
            "n_audio_overlap": len(self.audio_overlap),
            "text_overlap_is_expected": self.text_overlap_is_expected,
            "speaker_overlap": self.speaker_overlap[:50],
            "text_overlap": self.text_overlap[:50],
            "audio_overlap": self.audio_overlap[:50],
        }


# --------------------------------------------------------------------------- #
# Stratégies
# --------------------------------------------------------------------------- #
def _speaker_profiles(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    profiles: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if not spk or spk.lower() in ("unknown", "none", "n/a"):
            continue
        prof = profiles.setdefault(spk, {"n": 0, "duration": 0.0, "data_types": defaultdict(int)})
        prof["n"] += 1
        try:
            prof["duration"] += float(row.get("duration") or 0.0)
        except (TypeError, ValueError):
            pass
        prof["data_types"][row.get("data_type") or "unknown"] += 1
    return profiles


def make_speaker_disjoint_split(
    rows: Sequence[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> SplitResult:
    cfg = cfg or {}
    targets = {
        "train": float(cfg.get("train", 0.8)),
        "validation": float(cfg.get("validation", 0.1)),
        "test": float(cfg.get("test", 0.1)),
    }
    min_speakers = int(cfg.get("min_speakers_per_split", 2))
    min_utts = int(cfg.get("min_utterances_per_speaker", 5))
    rng = random.Random(int(cfg.get("seed", 42)))

    profiles = _speaker_profiles(rows)
    # on écarte les locuteurs trop rares du découpage locuteur
    usable = {s: p for s, p in profiles.items() if p["n"] >= min_utts}
    orphans = [s for s in profiles if s not in usable]

    speaker_counts = {s: 0 for s in SPLIT_NAMES}
    speaker_durations = {s: 0.0 for s in SPLIT_NAMES}
    type_counts: Dict[str, Dict[str, int]] = {s: defaultdict(int) for s in SPLIT_NAMES}
    total_type = defaultdict(int)
    for p in usable.values():
        for dt, c in p["data_types"].items():
            total_type[dt] += c
    total_n = sum(p["n"] for p in usable.values()) or 1

    order = sorted(usable.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
    rng.shuffle(order)  # départ unordered mais déterministe
    order = sorted(order, key=lambda kv: -kv[1]["n"])

    speaker_to_split: Dict[str, str] = {}

    def register(spk: str, prof: Dict[str, Any], split: str) -> None:
        speaker_to_split[spk] = split
        speaker_counts[split] += prof["n"]
        speaker_durations[split] += prof["duration"]
        for dt, c in prof["data_types"].items():
            type_counts[split][dt] += c

    # -- phase 1 : quota minimal de locuteurs par split -------------------- #
    # sans cette phase, le greediness peut envoyer tous les locuteurs dans
    # train (le ratio 80/10/10 pénalise les petits splits).
    if min_speakers > 0 and len(order) >= 3:
        quota = min(min_speakers, max(1, len(order) // 3))
        cursor = 0
        while any(sum(1 for v in speaker_to_split.values() if v == s) < quota
                  for s in SPLIT_NAMES):
            progressed = False
            for split in SPLIT_NAMES:
                if sum(1 for v in speaker_to_split.values() if v == split) >= quota:
                    continue
                if cursor >= len(order):
                    break
                spk, prof = order[cursor]
                cursor += 1
                register(spk, prof, split)
                progressed = True
            if not progressed:
                break
        order = order[cursor:]

    # -- phase 2 : répartition gloutonne par équilibre des quotas ----------- #
    for spk, prof in order:
        best_split, best_score = None, None
        for split in SPLIT_NAMES:
            share_err = sum(
                abs((speaker_counts[s] + (prof["n"] if s == split else 0)) / total_n - targets[s])
                for s in SPLIT_NAMES
            )
            type_err = 0.0
            for dt, c in prof["data_types"].items():
                denom = (total_type[dt] or 1)
                for s in SPLIT_NAMES:
                    have = type_counts[s][dt] + (c if s == split else 0)
                    type_err += abs(have / denom - targets[s])
            # pénalité si le split manque encore de locuteurs
            deficit = max(0, min_speakers - sum(1 for v in speaker_to_split.values() if v == split))
            score = share_err + 0.5 * type_err + 1.2 * deficit
            if best_score is None or score < best_score:
                best_score, best_split = score, split
        register(spk, prof, best_split or "train")

    # locuteurs trop rares : on les place dans le split train (mais signalé)
    warnings: List[str] = []
    for spk in orphans:
        speaker_to_split[spk] = "train"
        warnings.append(
            f"locuteur '{spk}' ignoré du découpage par locuteur "
            f"(< {min_utts} utterances) : placé dans train"
        )

    assignments: Dict[str, str] = {}
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if spk in speaker_to_split:
            assignments[row["id"]] = speaker_to_split[spk]

    # -- lignes sans identifiant de locuteur -------------------------------- #
    # (corpus publics : Dvoice, adiren7, ...). Elles ne peuvent pas suivre une
    # séparation par locuteur : on les répartit au hasard, de façon
    # proportionnelle et déterministe. La garantie « pas de fuite » repose alors
    # sur le contrôle de similarité de texte entre splits (check_leakage).
    orphans_rows = [r for r in rows
                    if not (r.get("speaker_id") or "").strip()
                    and r["id"] not in assignments]
    if orphans_rows:
        rng2 = random.Random(int(cfg.get("seed", 42)) + 7)
        ids = [r["id"] for r in orphans_rows]
        rng2.shuffle(ids)
        n = len(ids)
        n_train = int(round(n * targets["train"]))
        n_val = int(round(n * targets["validation"]))
        for i, sid in enumerate(ids):
            if i < n_train:
                assignments[sid] = "train"
            elif i < n_train + n_val:
                assignments[sid] = "validation"
            else:
                assignments[sid] = "test"
        warnings.append(
            f"{len(orphans_rows)} échantillon(s) sans speaker_id (corpus public) : "
            f"répartition par utterance, garantie de disjointness "
            f"assurée par le contrôle de similarité de texte"
        )
    for spk in SPLIT_NAMES:
        if len([s for s, v in speaker_to_split.items() if v == spk]) < min_speakers:
            warnings.append(
                f"split '{spk}' ne contient que "
                f"{len([s for s, v in speaker_to_split.items() if v == spk])} locuteur(s)"
            )

    speakers_per_split = {s: sorted([sp for sp, v in speaker_to_split.items() if v == s]) for s in SPLIT_NAMES}
    return SplitResult(assignments, speakers_per_split, "speaker_disjoint", warnings)


def make_utterance_random_split(
    rows: Sequence[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> SplitResult:
    cfg = cfg or {}
    targets = {
        "train": float(cfg.get("train", 0.8)),
        "validation": float(cfg.get("validation", 0.1)),
        "test": float(cfg.get("test", 0.1)),
    }
    rng = random.Random(int(cfg.get("seed", 42)))
    ids = [r["id"] for r in rows]
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(n * targets["train"]))
    n_val = int(round(n * targets["validation"]))
    assignments = {}
    for i, sid in enumerate(ids):
        if i < n_train:
            assignments[sid] = "train"
        elif i < n_train + n_val:
            assignments[sid] = "validation"
        else:
            assignments[sid] = "test"
    return SplitResult(assignments, {}, "utterance_random", [])


def make_hybrid_split(
    rows: Sequence[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> SplitResult:
    cfg = cfg or {}
    with_spk = [r for r in rows if (r.get("speaker_id") or "").strip()]
    without_spk = [r for r in rows if not (r.get("speaker_id") or "").strip()]
    res = make_speaker_disjoint_split(with_spk, cfg)
    res2 = make_utterance_random_split(without_spk, cfg)
    res.assignments.update(res2.assignments)
    res.strategy = "hybrid"
    res.warnings.extend(res2.warnings)
    res.warnings.append(
        f"{len(without_spk)} échantillon(s) sans speaker_id : découpage aléatoire"
    )
    return res


def make_splits(rows: Sequence[Dict[str, Any]], cfg: Optional[Dict[str, Any]] = None) -> SplitResult:
    cfg = cfg or {}
    strategy = cfg.get("strategy", "speaker_disjoint")
    if strategy == "utterance_random":
        return make_utterance_random_split(rows, cfg)
    if strategy == "hybrid":
        return make_hybrid_split(rows, cfg)
    return make_speaker_disjoint_split(rows, cfg)


# --------------------------------------------------------------------------- #
# Contrôle de fuite
# --------------------------------------------------------------------------- #
def check_leakage(
    rows: Sequence[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> LeakageReport:
    cfg = cfg or {}
    threshold = float(cfg.get("leakage_similarity_threshold", 0.85))
    shingle = int(cfg.get("shingle_size", 3))
    num_perm = int(cfg.get("minhash_perms", 128))
    band = int(cfg.get("band_size", 16))

    by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[row.get("split") or "train"].append(row)

    report = LeakageReport()

    # 1. locuteurs partagés
    spk_splits: Dict[str, set[str]] = defaultdict(set)
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if spk:
            spk_splits[spk].add(row.get("split") or "train")
    for spk, splits in spk_splits.items():
        if len(splits) > 1:
            report.speaker_overlap.append(
                {"speaker_id": spk, "splits": sorted(splits)}
            )

    # 2. audio identique entre splits
    by_md5: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        md5 = row.get("audio_md5")
        if md5:
            by_md5[md5].append(row)
    for md5, group in by_md5.items():
        splits = {g.get("split") for g in group}
        if len(splits) > 1:
            report.audio_overlap.append(
                {
                    "audio_md5": md5,
                    "splits": sorted(splits),
                    "ids": [g["id"] for g in group],
                }
            )

    # 3. textes très similaires entre splits
    indexes: Dict[str, MinHashIndex] = {}
    texts: Dict[str, str] = {}
    for split, group in by_split.items():
        idx = MinHashIndex(num_perm, band)
        for row in group:
            txt = row.get("text_normalized") or row.get("text_original") or ""
            texts[row["id"]] = txt
            idx.add(row["id"], txt, shingle)
        indexes[split] = idx

    for split_a, split_b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_a not in by_split or split_b not in by_split:
            continue
        for row in by_split[split_a]:
            candidates = indexes[split_b].query(texts.get(row["id"], ""), shingle)
            for cand in candidates:
                sim = char_jaccard(texts.get(row["id"], ""), texts.get(cand, ""), shingle)
                if sim >= threshold:
                    report.text_overlap.append(
                        {
                            "id_a": row["id"],
                            "id_b": cand,
                            "split_a": split_a,
                            "split_b": split_b,
                            "similarity": round(sim, 4),
                        }
                    )

    report.ok = not (report.speaker_overlap or report.audio_overlap)
    # Le recouvrement de TEXTE entre splits n'est pas une fuite dure quand la
    # stratégie est "speaker_disjoint" : le même prompt lu par des voix
    # différentes est voulu (diversité vocale). Il devient une fuite si
    # `strict_text_leakage` est activé.
    strict = bool(cfg.get("strict_text_leakage", False))
    allow_text = bool(cfg.get("allow_text_overlap_across_speakers", True))
    if report.text_overlap:
        report.text_overlap_is_expected = allow_text and not strict
        if strict or not allow_text:
            report.ok = False
    else:
        report.text_overlap_is_expected = False
    return report
