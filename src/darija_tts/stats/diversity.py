"""Mesure de la diversité du dataset (locuteurs, styles, types de phrases,
longueurs, vocabulaire, nombres/dates/noms propres, formalité)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

from ..text.tokenize import sentence_types, tokens_folded
from ..utils import LOG

DATE_PATTERNS = [
    r"\b\d{1,2}[\/\-.]\d{1,2}([\/\-.]\d{2,4})?\b",
    r"\b\d{4}-\d{2}-\d{2}\b",
    r"\b(19|20)\d{2}\b",
    r"\b(واحد|اثنين|ثلاثة|أربعة|خمسة|ستة|سبعة|ثمانية|تسعة|عشرة|عشرون|ثلاثون|أربعون|خمسون)\b",
]
NUMBER_RE = re.compile(r"\d+")
PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")  # capitalisation latine
ARABIC_PROPER_RE = re.compile(r"\b(سيدي|سيدة|الله|محمد|أحمد|فاطمة|عائشة|خديجة|يوسف|علي|حسن|حسين)\b")

SENTENCE_TYPE_ORDER = ["question", "statement", "negation", "command", "exclamation", "fragment"]


def _length_bucket(n_chars: int) -> str:
    if n_chars < 20:
        return "very_short(0-19)"
    if n_chars < 50:
        return "short(20-49)"
    if n_chars < 100:
        return "medium(50-99)"
    if n_chars < 180:
        return "long(100-179)"
    return "very_long(180+)"


def classify_formality(text: str, cfg: Optional[Dict[str, Any]] = None) -> str:
    cfg = cfg or {}
    formal = [m.lower() for m in cfg.get("formal_markers", [])]
    informal = [m.lower() for m in cfg.get("informal_markers", [])]
    t = (text or "").lower()
    f_score = sum(1 for m in formal if m in t)
    i_score = sum(1 for m in informal if m in t)
    if f_score > i_score:
        return "formal"
    if i_score > f_score:
        return "informal"
    return "neutral"


def has_number(text: str) -> bool:
    return bool(NUMBER_RE.search(text or ""))


def has_date(text: str) -> bool:
    t = text or ""
    return any(re.search(p, t) for p in DATE_PATTERNS)


def has_proper_noun(text: str) -> bool:
    t = text or ""
    return bool(PROPER_NOUN_RE.search(t) or ARABIC_PROPER_RE.search(t))


def compute_diversity(
    rows: Sequence[Dict[str, Any]],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Calcule les indicateurs de diversité. Retourne un dict structuré."""
    cfg = cfg or {}
    n = len(rows)
    stats: Dict[str, Any] = {"n_samples": n}
    if n == 0:
        return stats

    # -- locuteurs ---------------------------------------------------------- #
    speakers = Counter()
    speaker_region: Dict[str, str] = {}
    speaker_gender: Dict[str, str] = {}
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if spk:
            speakers[spk] += 1
    stats["n_speakers"] = len(speakers)
    stats["utterances_per_speaker_mean"] = round(n / max(len(speakers), 1), 2)
    stats["utterances_per_speaker_min"] = min(speakers.values()) if speakers else 0
    stats["utterances_per_speaker_max"] = max(speakers.values()) if speakers else 0

    # -- types de source ---------------------------------------------------- #
    for field in ("data_type", "source", "license", "dialect", "script", "split",
                  "speaker_gender", "dialect_region", "speech_style", "formality"):
        counter = Counter()
        for row in rows:
            value = (row.get(field) or "unknown").strip() or "unknown"
            counter[value] += 1
        stats[f"dist_{field}"] = dict(counter.most_common())

    # -- types de phrase ---------------------------------------------------- #
    type_counter: Counter = Counter()
    for row in rows:
        text = row.get("text_normalized") or row.get("text_original") or ""
        found = sentence_types(text)
        for t in found:
            type_counter[t] += 1
        row["sentence_type"] = "|".join(found)
    stats["dist_sentence_type"] = {k: type_counter.get(k, 0) for k in SENTENCE_TYPE_ORDER}
    stats["sentence_type_coverage"] = round(
        sum(1 for k in SENTENCE_TYPE_ORDER if type_counter.get(k, 0) > 0) / len(SENTENCE_TYPE_ORDER), 3
    )

    # -- longueurs ---------------------------------------------------------- #
    lengths = [len((r.get("text_normalized") or r.get("text_original") or "").strip()) for r in rows]
    lengths_sorted = sorted(lengths)
    stats["char_len_mean"] = round(sum(lengths) / n, 2)
    stats["char_len_median"] = lengths_sorted[n // 2]
    stats["char_len_p05"] = lengths_sorted[int(0.05 * (n - 1))]
    stats["char_len_p95"] = lengths_sorted[int(0.95 * (n - 1))]
    stats["char_len_min"] = lengths_sorted[0]
    stats["char_len_max"] = lengths_sorted[-1]
    bucket = Counter(_length_bucket(x) for x in lengths)
    stats["dist_length_bucket"] = dict(bucket.most_common())

    token_counts = [len(tokens_folded(r.get("text_normalized") or r.get("text_original") or "")) for r in rows]
    stats["token_len_mean"] = round(sum(token_counts) / n, 2)
    stats["token_len_median"] = sorted(token_counts)[n // 2]

    # -- contenu spécifique -------------------------------------------------- #
    num_count = sum(1 for r in rows if has_number(r.get("text_normalized") or ""))
    date_count = sum(1 for r in rows if has_date(r.get("text_normalized") or ""))
    prop_count = sum(1 for r in rows if has_proper_noun(r.get("text_normalized") or ""))
    cs_count = sum(1 for r in rows if (r.get("is_code_switched") or "").lower() in ("true", "1"))
    stats["n_with_number"] = num_count
    stats["n_with_date"] = date_count
    stats["n_with_proper_noun"] = prop_count
    stats["n_code_switched"] = cs_count
    stats["coverage_number"] = round(num_count / n, 3)
    stats["coverage_date"] = round(date_count / n, 3)
    stats["coverage_proper_noun"] = round(prop_count / n, 3)

    # -- vocabulaire ---------------------------------------------------------- #
    all_tokens: List[str] = []
    for row in rows:
        all_tokens.extend(tokens_folded(row.get("text_normalized") or ""))
    vocab = Counter(all_tokens)
    stats["vocab_size"] = len(vocab)
    stats["type_token_ratio"] = round(len(vocab) / max(len(all_tokens), 1), 4)
    stats["hapax_ratio"] = round(sum(1 for c in vocab.values() if c == 1) / max(len(vocab), 1), 4)
    stats["top_tokens"] = vocab.most_common(50)

    # -- catégories lexicales -------------------------------------------------- #
    prof_kw = [k.lower() for k in cfg.get("professional_keywords", [])]
    hits = Counter()
    for row in rows:
        t = (row.get("text_normalized") or "").lower()
        for kw in prof_kw:
            if kw in t:
                hits[kw] += 1
    stats["professional_keyword_hits"] = dict(hits.most_common())
    stats["n_professional"] = sum(1 for r in rows if any(
        kw in (r.get("text_normalized") or "").lower() for kw in prof_kw))
    stats["coverage_professional"] = round(stats["n_professional"] / n, 3)

    # -- cibles de qualité ------------------------------------------------------ #
    min_speakers = int(cfg.get("min_speakers", 8))
    min_regions = int(cfg.get("min_regions", 3))
    regions = {v for v in stats.get("dist_dialect_region", {}).keys() if v not in ("unknown", "")}
    stats["target_min_speakers_met"] = len(speakers) >= min_speakers
    stats["target_min_regions_met"] = len(regions) >= min_regions
    stats["n_regions"] = len(regions)

    # -- profils de locuteurs -------------------------------------------------- #
    per_speaker: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if not spk:
            continue
        prof = per_speaker.setdefault(
            spk, {"n": 0, "duration": 0.0, "chars": 0, "types": Counter(), "data_types": Counter()}
        )
        prof["n"] += 1
        prof["chars"] += len(row.get("text_normalized") or "")
        try:
            prof["duration"] += float(row.get("duration") or 0.0)
        except (TypeError, ValueError):
            pass
        for t in (row.get("sentence_type") or "").split("|"):
            if t:
                prof["types"][t] += 1
        prof["data_types"][row.get("data_type") or "unknown"] += 1
    stats["per_speaker"] = {
        spk: {
            "n": p["n"],
            "duration": round(p["duration"], 2),
            "chars": p["chars"],
            "types": dict(p["types"]),
            "data_types": dict(p["data_types"]),
        }
        for spk, p in per_speaker.items()
    }
    return stats


def statistics_rows(stats: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Transforme le dict de stats en lignes CSV (format long)."""
    rows: List[Dict[str, Any]] = []
    for key, value in stats.items():
        if key.startswith("dist_") and isinstance(value, dict):
            dimension = key[5:]
            total = sum(value.values()) or 1
            for category, count in value.items():
                rows.append(
                    {
                        "dimension": dimension,
                        "category": category,
                        "count": count,
                        "percent": round(100.0 * count / total, 2),
                    }
                )
        elif isinstance(value, (int, float, str, bool)) and not isinstance(value, dict):
            rows.append({"dimension": "scalar", "category": key, "count": value, "percent": ""})
    return rows
