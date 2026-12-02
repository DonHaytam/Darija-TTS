"""Normalisation et politique de transcription de la darija.

POLITIQUE RETENUE
-----------------
* Écriture **canonique** du dataset : **alphabet arabe** (orthographe
  phonétique marocaine : ڭ ڨ ڤ ڥ ݣ گ).
* L'**Arabizi** (latin) est conservé dans un champ séparé (`text_arabizi`)
  et sert de *clé de recherche* alternative, jamais de forme d'entraînement
  principale (ambiguïté phonétique trop forte : ch/sh, 3/9, 7, 2, gg...).

Champs produits
---------------
``text_original``    : la chaîne brute, telle que fournie par la source.
``text_normalized``  : forme canonique (alphabet arabe) normalisée.
``text_tts``         : forme finale destinée au TTS (nombres et symboles
                        dépliés, diacritiques retirés, ponctuation terminale).
``text_arabizi``     : forme latine (fournie ou générée).
``text_key``         : clé de déduplication (arabe, pliée).
``text_key_roman``   : clé de déduplication (latine, pliée).
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .arabizi import arabic_to_arabizi, arabic_to_arabizi_words, arabizi_to_arabic, detect_script
from ..utils import sha1_text

# --------------------------------------------------------------------------- #
# Tableaux de caractères
# --------------------------------------------------------------------------- #
TASHKEEL = "ًٌٍَُِّْٰٕٓٔ"
TATWEEL = "\u0640"
ALEF_VARIANTS = "\u0622\u0623\u0625\u0671\u0649"  # آ أ إ ٱ ى
ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
EXT_ARABIC_INDIC = "۰۱۲۳۴۵۶۷۸۹"
PUNCT_CHARS = "؟?!.،,؛;:\u061b\u061f…\"'«»()[]{}\u2013\u2014-_/\\|@#$%^&*+=<>~`"

DARIJA_LETTER_FOLD = {
    "\u06ad": "\u0643",  # ڭ -> ك
    "\u06af": "\u0643",  # گ -> ك
    "\u06a8": "\u0628",  # ڨ -> ب
    "\u06a4": "\u0641",  # ڤ -> ف
    "\u06a5": "\u0647",  # ڥ -> ه
    "\u06a3": "\u0639",  # ݣ -> ع
    "\u06a7": "\u062f",  # ڧ -> د
    "\u06aa": "\u0643",  # ک -> ك
    "\u06ab": "\u0643",  # ک -> ك
    "\u06ad": "\u0643",
}

# --------------------------------------------------------------------------- #
# Nombres en mots (arabe standard, convention TTS)
# --------------------------------------------------------------------------- #
UNITS = ["", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة"]
TEENS = [
    "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر",
    "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر",
]
TENS = ["", "", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
HUNDREDS = ["", "مائة", "مائتان", "ثلاثمائة", "أربعمائة", "خمسمائة", "ستمائة", "سبعمائة", "ثمانمائة", "تسعمائة"]


def _int_to_arabic(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 0:
        return "سالب " + _int_to_arabic(-n)
    parts: List[str] = []
    if n >= 1_000_000_000:
        parts.append(_int_to_arabic(n // 1_000_000_000) + " مليار")
        n %= 1_000_000_000
    if n >= 1_000_000:
        parts.append(_int_to_arabic(n // 1_000_000) + " مليون")
        n %= 1_000_000
    if n >= 1000:
        k = n // 1000
        if k == 1:
            parts.append("ألف")
        elif k == 2:
            parts.append("ألفان")
        elif k <= 10:
            parts.append(_int_to_arabic(k) + " آلاف")
        else:
            parts.append(_int_to_arabic(k) + " ألف")
        n %= 1000
    if n >= 100:
        h, n = divmod(n, 100)
        parts.append(HUNDREDS[h])
    if n >= 20:
        t, u = divmod(n, 10)
        parts.append((UNITS[u] + " و" + TENS[t]) if u else TENS[t])
    elif n >= 10:
        parts.append(TEENS[n - 10])
    elif n > 0:
        parts.append(UNITS[n])
    return " ".join(parts)


def _expand_number(token: str) -> str:
    """Déplie un nombre (entier / décimal / pourcentage) en mots arabes."""
    token = token.strip()
    if not token:
        return token
    percent = token.endswith("%")
    if percent:
        token = token[:-1]
    token = token.replace(",", ".")
    if "." in token:
        int_part, _, dec_part = token.partition(".")
        try:
            out = _int_to_arabic(int(int_part or "0")) + " فاصلة "
            for d in dec_part:
                out += UNITS[int(d)] + " "
            out = out.strip()
        except ValueError:
            return token
    else:
        try:
            out = _int_to_arabic(int(token))
        except ValueError:
            return token
    return out + " بالمائة" if percent else out


SYMBOL_MAP = {
    "€": " يورو ",
    "$": " دولار ",
    "£": " جنيه ",
    "%": " بالمائة ",
    "&": " و ",
    "@": " آت ",
    "+": " زائد ",
    "=": " يساوي ",
    "°": " درجة ",
    "٪": " بالمائة ",
    "&amp;": " و ",
    "©": " ",
    "®": " ",
    "™": " ",
    "…": " ... ",
    "*": " ",
    "_": " ",
    "|": " ",
    "~": " ",
    "`": " ",
    "^": " ",
}


# --------------------------------------------------------------------------- #
# Normalisations élémentaires
# --------------------------------------------------------------------------- #
def normalize_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\r", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_tashkeel(text: str) -> str:
    return "".join(ch for ch in text if ch not in TASHKEEL)


def strip_tatweel(text: str) -> str:
    return text.replace(TATWEEL, "")


def unify_letters(text: str, opts: Dict[str, bool]) -> str:
    """Applique les règles d'unification orthographique de la darija."""
    if opts.get("unify_alef", True):
        for ch in "\u0622\u0623\u0625\u0671":
            text = text.replace(ch, "\u0627")
    if opts.get("unify_alif_maqsura", True):
        text = text.replace("\u0649", "\u064a")
    if opts.get("unify_ta_marbuta", True):
        text = text.replace("\u0629", "\u0647")
    if opts.get("unify_hamza_on_line", True):
        text = text.replace("\u0624", "\u0648").replace("\u0626", "\u064a")
    return text


def normalize_digits(text: str) -> str:
    out = []
    for ch in text:
        if ch in ARABIC_INDIC:
            out.append(str(ARABIC_INDIC.index(ch)))
        elif ch in EXT_ARABIC_INDIC:
            out.append(str(EXT_ARABIC_INDIC.index(ch)))
        else:
            out.append(ch)
    return "".join(out)


def strip_diacritics_latin(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def expand_symbols(text: str) -> str:
    for src, dst in SYMBOL_MAP.items():
        text = text.replace(src, dst)
    return text


def expand_numbers(text: str) -> str:
    def repl(match: "re.Match[str]") -> str:
        return " " + _expand_number(match.group(0)) + " "

    # on évite d'écraser les années comme 1990 -> تسعمائة (convention TTS ok)
    return re.sub(r"\d+(?:[.,]\d+)?%?", repl, text)


# --------------------------------------------------------------------------- #
# Normalisation morphologique minimale (préfixes de personne)
# --------------------------------------------------------------------------- #
# En darija, le présent se construit avec un préfixe de personne :
#   ك- (1sg)  كت- (2sg f.)  كن- (1pl)  كان- (3sg) ...
# « كدير / كتدير / كندير / كنتدير » désignent souvent la même action :
# on retire donc le préfixe pour la CLÉ de déduplication (jamais pour le
# texte final d'entraînement).
AR_PREFIXES = ["كت", "كن", "ك"]
AR_PREFIX_STOPLIST = {
    "كتير", "كتاب", "كتب", "كاتب", "كتابة", "كنيسة", "كاين", "كان", "كيف",
    "كات", "كول", "كثر", "كر", "كبر", "كف", "كسل", "كرب", "كلا", "كتر",
    "كلب", "كحة", "كهن", "كحل", "كيس", "كسك", "كتف", "كتيني",
}
LAT_PREFIXES = ["kant", "kat", "kan", "kn", "kt", "k"]
LAT_PREFIX_STOPLIST = {
    "ktir", "kitab", "ktab", "kateb", "knissa", "kayn", "kan", "kif", "kat",
    "kol", "kther", "kar", "kbar", "kef", "ksl", "klb", "kthf", "khn",
}


def _strip_person_prefix(token: str) -> str:
    """Retire le préfixe verbal de personne, si c'est sans risque."""
    if len(token) < 4:
        return token
    for pre in AR_PREFIXES:
        if token.startswith(pre) and len(token) - len(pre) >= 3:
            stem = token[len(pre):]
            if token in AR_PREFIX_STOPLIST or stem in AR_PREFIX_STOPLIST:
                return token
            return stem
    return token


def _strip_person_prefix_latin(token: str) -> str:
    if len(token) < 4:
        return token
    for pre in LAT_PREFIXES:
        if token.startswith(pre) and len(token) - len(pre) >= 3:
            stem = token[len(pre):]
            if token in LAT_PREFIX_STOPLIST or stem in LAT_PREFIX_STOPLIST:
                return token
            return stem
    return token


# --------------------------------------------------------------------------- #
# Table de variantes explicites (canonical <-> variantes)
# --------------------------------------------------------------------------- #
VARIANT_TABLE: Dict[str, str] = {}


def load_variant_table(path: str | Path) -> int:
    """Charge une table CSV `canonical,variant1,variant2,...`.

    Permet de fusionner explicitement des graphies équivalentes sans risquer
    de faux positif (par ex. « كدير » / « كتدير » / « كندير »).
    """
    import csv
    from pathlib import Path as _P

    p = _P(path)
    if not p.exists():
        return 0
    count = 0
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].lstrip().startswith("#"):
                continue
            canonical = row[0].strip()
            if not canonical:
                continue
            for variant in row[1:]:
                variant = variant.strip()
                if variant:
                    VARIANT_TABLE[variant] = canonical
                    count += 1
            VARIANT_TABLE[canonical] = canonical
    return count


# --------------------------------------------------------------------------- #
# Pliage pour la déduplication
# --------------------------------------------------------------------------- #
def fold_text(text: str, level: str = "medium") -> str:
    """Pliage canonique utilise pour la comparaison de textes."""
    text = unicodedata.normalize("NFC", text)
    text = strip_tashkeel(text)
    text = strip_tatweel(text)
    text = normalize_digits(text)
    # ponctuation -> espace
    text = "".join(" " if ch in PUNCT_CHARS else ch for ch in text)
    text = text.lower()
    if level in ("medium", "heavy"):
        text = unify_letters(text, {"unify_alef": True, "unify_alif_maqsura": True,
                                    "unify_ta_marbuta": True, "unify_hamza_on_line": True})
        text = text.replace("\u0621", "")  # hamza isolée
        text = strip_diacritics_latin(text)
        if VARIANT_TABLE:
            text = " ".join(VARIANT_TABLE.get(w, w) for w in text.split())
        text = " ".join(_strip_person_prefix(w) for w in text.split())
    if level == "heavy":
        for src, dst in DARIJA_LETTER_FOLD.items():
            text = text.replace(src, dst)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fold_roman(text: str) -> str:
    text = strip_diacritics_latin(text.lower())
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    if VARIANT_TABLE:
        text = " ".join(VARIANT_TABLE.get(w, w) for w in text.split())
    text = " ".join(_strip_person_prefix_latin(w) for w in text.split())
    return text


# --------------------------------------------------------------------------- #
# Normalisation complète
# --------------------------------------------------------------------------- #
@dataclass
class NormalizedText:
    text_original: str
    text_normalized: str = ""
    text_tts: str = ""
    text_arabizi: str = ""
    script: str = "none"
    norm_confidence: float = 1.0
    text_key: str = ""
    text_key_roman: str = ""
    flags: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "text_original": self.text_original,
            "text_normalized": self.text_normalized,
            "text_tts": self.text_tts,
            "text_arabizi": self.text_arabizi,
            "script": self.script,
            "norm_confidence": self.norm_confidence,
            "text_key": self.text_key,
            "text_key_roman": self.text_key_roman,
        }


def normalize_text(text: str, cfg: Optional[Dict[str, bool]] = None) -> NormalizedText:
    """Applique la politique de transcription complète à une chaîne brute."""
    cfg = cfg or {}
    original = (text or "").strip()
    flags: List[str] = []

    if not original:
        return NormalizedText(text_original="", text_normalized="", text_tts="",
                              text_arabizi="", script="none", norm_confidence=0.0,
                              text_key=sha1_text(""), text_key_roman=sha1_text(""))

    original = normalize_whitespace(original)
    script = detect_script(original)
    confidence = 1.0

    arabizi = ""
    if script == "arabic":
        normalized = original
    elif script == "latin":
        arabizi = original
        converted, confidence = arabizi_to_arabic(original)
        normalized = converted
        if confidence < float(cfg.get("arabizi_conversion_min_confidence", 0.6)):
            flags.append("arabizi_low_confidence")
    else:  # mixed
        flags.append("mixed_script")
        arabizi_part, conf_a = arabizi_to_arabic(original)
        normalized = arabizi_part
        confidence = conf_a
        if conf_a < float(cfg.get("arabizi_conversion_min_confidence", 0.6)):
            flags.append("arabizi_low_confidence")

    # --- normalisation orthographique -------------------------------------
    normalized = strip_tatweel(normalized) if cfg.get("remove_tatweel", True) else normalized
    normalized = unify_letters(normalized, cfg)
    if cfg.get("convert_digits", True):
        normalized = normalize_digits(normalized)
    normalized = normalize_whitespace(normalized)

    # --- forme arabe si on partait d'une source latine ----------------------
    if script == "latin" and not arabizi:
        arabizi = arabic_to_arabizi(normalized)

    # --- version destinée au TTS ------------------------------------------
    tts = normalized
    if cfg.get("expand_symbols_in_tts", True):
        tts = expand_symbols(tts)
    if cfg.get("expand_numbers_in_tts", True):
        tts = expand_numbers(tts)
    if cfg.get("strip_tashkeel_in_tts", True):
        tts = strip_tashkeel(tts)
    tts = normalize_whitespace(tts)
    if cfg.get("keep_terminal_punctuation", True) and tts and tts[-1] not in "؟?!.،":
        tts += "؟" if "?" in tts else ("." if "." in tts else "")

    # --- clés ---------------------------------------------------------------
    level = cfg.get("dedup_fold_level", "medium")
    key_arab = fold_text(normalized, level)
    if script == "latin":
        roman_source = arabizi or original
    else:
        # transcription latine par lexique : permet de comparer un texte
        # arabe et un texte Arabizi qui décrivent la même phrase.
        roman_source = arabic_to_arabizi_words(normalized)
    key_roman = fold_roman(roman_source)

    return NormalizedText(
        text_original=original,
        text_normalized=normalized,
        text_tts=tts,
        text_arabizi=arabizi,
        script=script,
        norm_confidence=round(confidence, 4),
        text_key=sha1_text(key_arab),
        text_key_roman=sha1_text(key_roman),
        flags=flags,
    )
