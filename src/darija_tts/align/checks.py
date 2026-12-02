"""Alignement texte ↔ audio et détection des anomalies.

Chaîne de contrôle :  audio → transcription (ASR ou humain) → vérification
On évalue trois signaux complémentaires :
  1. **plausibilité de la durée** (longueur du texte vs durée du signal) ;
  2. **aller-retour ASR** (le texte de référence est-il bien ce qui est dit ?) ;
  3. **répétitions / mots non prononcés** (analyse lexicale).
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..text.tokenize import detect_repetition, find_differences, tokens_folded
from ..utils import LOG


@dataclass
class AlignResult:
    align_score: float = 0.0
    flags: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    needs_review: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "align_score": round(self.align_score, 4),
            "align_flags": ";".join(self.flags),
            "align_details": self.details,
            "align_needs_review": self.needs_review,
        }


# --------------------------------------------------------------------------- #
# 1. Plausibilité de la durée
# --------------------------------------------------------------------------- #
def expected_duration(text: str, chars_per_second: float = 4.2) -> float:
    """Durée attendue en secondes, à partir du nombre de caractères utiles."""
    n = len(re.sub(r"\s+", " ", text or "").strip())
    return n / max(chars_per_second, 0.1)


def duration_check(text: str, duration: float, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or {}
    cps = float(cfg.get("chars_per_second", 4.2))
    tol = float(cfg.get("duration_tolerance", 0.45))
    min_cps = float(cfg.get("min_chars_per_second", 1.8))
    max_cps = float(cfg.get("max_chars_per_second", 12.0))

    n_chars = len(re.sub(r"\s+", " ", text or "").strip())
    if n_chars == 0 or duration <= 0:
        return {"ok": False, "flag": "no_text_or_audio", "cps": 0.0, "expected": 0.0,
                "ratio": 0.0, "message": "texte vide ou audio sans durée"}
    cps = n_chars / duration
    exp = n_chars / cps
    ratio = duration / exp if exp else 0.0
    ok = min_cps <= cps <= max_cps
    flag = "" if ok else "duration_outlier"
    message = ""
    if not ok:
        if cps < min_cps:
            message = (f"débit trop lent ({cps:.1f} car/s < {min_cps}) : "
                       f"texte plus long que l'audio ou texte artificiel")
        else:
            message = (f"débit trop rapide ({cps:.1f} car/s > {max_cps}) : "
                       f"texte plus court que l'audio ou texte tronqué")
    return {
        "ok": ok,
        "flag": flag,
        "cps": round(cps, 3),
        "expected_duration": round(exp, 3),
        "actual_duration": round(duration, 3),
        "duration_ratio": round(ratio, 3),
        "within_tolerance": abs(ratio - 1.0) <= tol,
        "message": message,
    }


# --------------------------------------------------------------------------- #
# 2. Aller-retour ASR
# --------------------------------------------------------------------------- #
def asr_roundtrip_check(
    reference: str,
    hypothesis: str,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = cfg or {}
    min_jac = float(cfg.get("asr_roundtrip_min_jaccard", 0.45))
    if not hypothesis or not hypothesis.strip():
        return {"ok": True, "skipped": True, "jaccard": None, "flag": "",
                "missing": [], "extra": [], "wer_approx": None,
                "message": "pas de transcription ASR disponible"}
    diff = find_differences(reference, hypothesis)
    ok = diff["jaccard"] >= min_jac
    extra_ratio = (len(diff["extra"]) / diff["hyp_tokens"]) if diff["hyp_tokens"] else 0.0
    flag = "" if ok else "transcription_mismatch"
    if ok and extra_ratio > 0.35:
        flag = "extra_words"
    message = ""
    if not ok:
        message = (f"similarité ASR/ref {diff['jaccard']:.2f} < {min_jac} ; "
                   f"{len(diff['missing'])} mot(s) manquant(s), {len(diff['extra'])} en trop")
    return {
        "ok": ok,
        "skipped": False,
        "jaccard": diff["jaccard"],
        "wer_approx": diff["wer_approx"],
        "missing": diff["missing"][:20],
        "extra": diff["extra"][:20],
        "extra_ratio": round(extra_ratio, 3),
        "flag": flag,
        "message": message,
    }


# --------------------------------------------------------------------------- #
# 3. Répétitions
# --------------------------------------------------------------------------- #
def repetition_check(text: str, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = cfg or {}
    max_rep = int(cfg.get("max_token_repetition", 3))
    toks = tokens_folded(text)
    if not toks:
        return {"ok": True, "flag": "", "message": ""}
    counts: Dict[str, int] = {}
    for t in toks:
        counts[t] = counts.get(t, 0) + 1
    worst, worst_n = max(counts.items(), key=lambda kv: kv[1])
    is_rep = worst_n > max_rep or detect_repetition(text, max_rep)
    return {
        "ok": not is_rep,
        "flag": "possible_repetition" if is_rep else "",
        "repeated_token": worst if worst_n > max_rep else "",
        "repeated_count": worst_n,
        "message": (f"mot « {worst} » répété {worst_n} fois" if worst_n > max_rep else ""),
    }


# --------------------------------------------------------------------------- #
# 4. Longueur de texte / cohérence
# --------------------------------------------------------------------------- #
def length_check(text: str, max_chars: int = 300, min_chars: int = 3) -> Dict[str, Any]:
    n = len((text or "").strip())
    if n == 0:
        return {"ok": False, "flag": "empty_text", "message": "texte vide"}
    if n < min_chars:
        return {"ok": False, "flag": "text_too_short", "message": f"texte trop court ({n} car.)"}
    if n > max_chars:
        return {"ok": False, "flag": "text_too_long", "message": f"texte trop long ({n} car.)"}
    return {"ok": True, "flag": "", "message": ""}


def mixed_script_check(text: str) -> Dict[str, Any]:
    """Détecte le code-switching (français/anglais incrusté) : à conserver mais
    à signaler, car il modifie les prononciations."""
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    if arabic == 0 or latin == 0:
        return {"ok": True, "flag": "", "ratio": 0.0}
    ratio = min(arabic, latin) / max(arabic, latin)
    return {
        "ok": True,
        "flag": "code_switching" if ratio > 0.08 else "",
        "ratio": round(ratio, 3),
    }


# --------------------------------------------------------------------------- #
# Alignement complet
# --------------------------------------------------------------------------- #
def align_sample(
    text: str,
    duration: float,
    asr_transcript: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> AlignResult:
    """Combine tous les contrôles et calcule un score d'alignement 0-1."""
    cfg = cfg or {}
    result = AlignResult()
    flags: List[str] = []

    len_res = length_check(text)
    if not len_res["ok"]:
        flags.append(len_res["flag"])
    result.details["length"] = len_res

    dur_res = duration_check(text, duration, cfg)
    if dur_res.get("flag"):
        flags.append(dur_res["flag"])
    result.details["duration"] = dur_res

    rep_res = repetition_check(text, cfg)
    if rep_res.get("flag"):
        flags.append(rep_res["flag"])
    result.details["repetition"] = rep_res

    mix_res = mixed_script_check(text or "")
    if mix_res.get("flag"):
        flags.append("code_switching")
    result.details["script"] = mix_res

    asr_res = asr_roundtrip_check(text or "", asr_transcript or "", cfg)
    if asr_res.get("flag"):
        flags.append(asr_res["flag"])
    result.details["asr"] = asr_res

    # -- score ------------------------------------------------------------- #
    dur_score = 1.0
    if dur_res.get("cps"):
        cps = dur_res["cps"]
        lo, hi = float(cfg.get("min_chars_per_second", 1.8)), float(cfg.get("max_chars_per_second", 12.0))
        if cps < lo:
            dur_score = max(0.0, 1.0 - (lo - cps) / lo)
        elif cps > hi:
            dur_score = max(0.0, 1.0 - (cps - hi) / hi)
    asr_score = 1.0 if asr_res.get("skipped") else float(asr_res.get("jaccard", 0.0))
    rep_score = 0.5 if rep_res.get("flag") else 1.0
    len_score = 1.0 if len_res["ok"] else 0.0

    weights = {"duration": 0.35, "asr": 0.45, "repetition": 0.1, "length": 0.1}
    score = (
        dur_score * weights["duration"]
        + asr_score * weights["asr"]
        + rep_score * weights["repetition"]
        + len_score * weights["length"]
    )
    result.align_score = round(max(0.0, min(1.0, score)), 4)
    result.flags = sorted(set(flags))
    result.needs_review = any(
        f in result.flags
        for f in ("transcription_mismatch", "possible_repetition", "duration_outlier",
                  "extra_words", "text_too_long")
    )
    return result


# --------------------------------------------------------------------------- #
# Alignement forcé (optionnel)
# --------------------------------------------------------------------------- #
def run_forced_aligner(audio_path: str, text: str, output_dir: str,
                       mfa_cmd: str = "mfa") -> Optional[str]:
    """Lance Montreal Forced Aligner s'il est installé.

    Retourne le chemin du fichier .TextGrid, ou None si MFA n'est pas
    disponible (on retombe alors sur les vérifications heuristics).
    """
    if not shutil.which(mfa_cmd):
        LOG.info("MFA non installé : alignement forcé ignoré (%s)", audio_path)
        return None
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        mfa_cmd, "align", str(audio_path), text, str(out),
        "--output_format", "TextGrid", "--include_raw_files", "--clean",
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=600)
        grids = list(out.rglob("*.TextGrid"))
        return str(grids[0]) if grids else None
    except Exception as exc:  # pragma: no cover
        LOG.warning("MFA a échoué sur %s : %s", audio_path, exc)
        return None
