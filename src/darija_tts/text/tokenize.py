"""Tokenisation et mesures de similarité utilisées par l'alignement et la
déduplication (approximate, sans dépendance externe)."""
from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set, Tuple

from .normalize import fold_roman, fold_text

ARABIC_TOKEN_RE = re.compile(r"[\u0600-\u06ff]+|[\w']+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    """Découpe en mots (arabe ou latin), sans ponctuation."""
    if not text:
        return []
    return [t for t in ARABIC_TOKEN_RE.findall(text) if t.strip()]


def tokens_folded(text: str, level: str = "medium") -> List[str]:
    return [t for t in tokenize(fold_text(text, level)) if t]


def char_shingles(text: str, n: int = 3) -> Set[str]:
    """ shingles de caractères (robustes à la variation morphologique)."""
    text = fold_text(text, "medium").replace(" ", "")
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def token_jaccard(a: str, b: str) -> float:
    return jaccard(set(tokens_folded(a)), set(tokens_folded(b)))


def char_jaccard(a: str, b: str, n: int = 3) -> float:
    return jaccard(char_shingles(a, n), char_shingles(b, n))


def containment(a: str, b: str) -> float:
    """Part de a contenue dans b (0-1) : détecte les sous-ensembles."""
    ta, tb = set(tokens_folded(a)), set(tokens_folded(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def minhash_shingles(text: str, n: int = 3, num_perm: int = 128) -> Tuple[int, ...]:
    """Signature MinHash (déterministe) sur les shingles de caractères."""
    import hashlib

    shingles = char_shingles(text, n)
    if not shingles:
        return tuple([0] * num_perm)
    sig = []
    for i in range(num_perm):
        h = hashlib.md5(f"{i}".encode()).digest()
        best = None
        for sh in shingles:
            digest = hashlib.md5(h + sh.encode("utf-8")).digest()
            val = int.from_bytes(digest[:8], "big")
            if best is None or val < best:
                best = val
        sig.append(best or 0)
    return tuple(sig)


def minhash_similarity(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 0.0
    same = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return same / len(sig_a)


def roman_fold(text: str) -> str:
    return fold_roman(text)


def longest_common_substring(a: str, b: str) -> int:
    """Longueur de la plus longue sous-chaîne commune (indicateur de copié-collé)."""
    a, b = fold_text(a, "medium"), fold_text(b, "medium")
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
            else:
                cur[j] = 0
        prev = cur
    return best


def detect_repetition(text: str, max_repeat: int = 3) -> bool:
    """Détecte la répétition anormale d'un même mot ou d'une même bigramme."""
    toks = tokens_folded(text)
    if len(toks) < 4:
        return False
    counts: dict[str, int] = {}
    for t in toks:
        counts[t] = counts.get(t, 0) + 1
    if max(counts.values()) > max_repeat:
        return True
    bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    bc: dict[str, int] = {}
    for b in bigrams:
        bc[b] = bc.get(b, 0) + 1
    return max(bc.values()) > max_repeat + 1


def find_differences(reference: str, hypothesis: str) -> dict:
    """Compare deux transcriptions (référence vs ASR) et localise les écarts.

    Retourne :
        missing      : mots de la référence absents de l'hypothèse
        extra        : mots présents dans l'hypothèse mais absents de la référence
        jaccard      : similarité par jetons
        wER_approx   : (missing + extra) / len(reference)
    """
    ref = tokens_folded(reference)
    hyp = tokens_folded(hypothesis)
    ref_set, hyp_set = set(ref), set(hyp)
    missing = [t for t in ref if t not in hyp_set]
    extra = [t for t in hyp if t not in ref_set]
    jac = jaccard(ref_set, hyp_set)
    wer = (len(missing) + len(extra)) / len(ref) if ref else 1.0
    return {
        "missing": missing,
        "extra": extra,
        "jaccard": round(jac, 4),
        "wer_approx": round(wer, 4),
        "ref_tokens": len(ref),
        "hyp_tokens": len(hyp),
    }


def sentence_types(text: str) -> List[str]:
    """Types de phrase détectés (question, négation, exclamation, ...)."""
    found: List[str] = []
    folded = fold_text(text, "medium")
    arabic = "".join(ch for ch in folded if "\u0600" <= ch <= "\u06ff")
    if any(m in folded for m in ("?", "؟", "شنو", "واش", "كيفاش", "علاش", "فين", "شحال", "chno", "wach")):
        found.append("question")
    if any(m in folded for m in ("ما", "ماشي", "ما ك", "مش", "ماش", "ماكو", "machi", "mch", "makayn")):
        found.append("negation")
    if any(m in folded for m in ("!", "؟")) or arabic.startswith("الله"):
        found.append("exclamation")
    if any(m in folded for m in ("اسمع", "أعطني", "روح", "قل لي", "جيب", "شوف", "سميح")):
        found.append("command")
    if not found:
        found.append("statement")
    return found
