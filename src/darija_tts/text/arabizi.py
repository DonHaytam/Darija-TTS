"""Conversion Arabizi (latin) <-> Arabe (darija).

Objectif : pouvoir comparer / dédupliquer des phrases écrites dans des
systèmes d'écriture différents (latin "Chno katdir?" vs arabe "شنو كتدير؟").

Stratégie :
  * un lexique de mots darija fréquents (arabe canonique attendu) ;
  * des règles morphologiques/fonétiques de repli pour les mots hors lexique ;
  * un score de confiance : un texte n'est retenu comme équivalent à une
    version arabe que si la confiance dépasse `arabizi_conversion_min_confidence`.

L/arabe canonique de référence utilise l'orthographe "phonétique marocaine" :
    ڭ (g), ڨ (bb), ڤ (v), ڥ (h), ݣ (3/ʕ), گ, ڧ, ۷...
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# --------------------------------------------------------------------------- #
# Lexique : variantes latines -> forme arabe canonique
# --------------------------------------------------------------------------- #
LEXICON: Dict[str, str] = {}


def _add(arabic: str, *variants: str) -> None:
    for v in variants:
        LEXICON[v] = arabic


# -- mots outils / questions ------------------------------------------------ #
_add("شنو", "chno", "chnou", "chnu", "chnou?", "shno", "chno?", "achno", "achno", "ch-nou")
_add("شكون", "chkoun", "chkoun?", "ch9oun", "chkon", "shkoun", "chkoun howa", "chakoun")
_add("واش", "wach", "wach?", "wash", "wache", "wach 3andek", "ouach")
_add("كيفاش", "kifach", "kifash", "kifach?", "kifachh", "kifach kifach", "kifach ")
_add("علاش", "3lach", "3lach?", "alach", "3lach 3lach")
_add("فين", "fin", "fin?", "fayn", "fin fin")
_add("شحال", "chhal", "chhal?", "ch7al", "chhal bezzaf")
_add("أين", "ayn", "ayn?", "ain")
_add("كيف", "kif", "kif?", "kif kif")
_add("متى", "imta", "imta?", "matta", "mta")
_add("ليش", "3lach")

# -- verbes / substantifs courants ------------------------------------------ #
_add("ماشي", "machi", "machi?", "mchach", "mch")
_add("بزاف", "bzaf", "bzaf?", "bezaf", "bezzaf", "bzef")
_add("دابا", "daba", "daba?", "daba daba", "dabaa")
_add("غادي", "ghadi", "ghadi?", "ghedy", "ghadi y")
_add("كنت", "kent", "kent?", "kount", "kont")
_add("كنتي", "kenti", "kenti?", "kounti")
_add("كنو", "kanno", "kinnou")
_add("خدم", "khdem", "khdem?", "khadem", "khdem")
_add("خدمة", "khedma", "khedma?", "khedma")
_add("كتدير", "katdir", "katdir?", "katdeer", "kanddir", "kndir", "kdir", "kdair")
_add("كتديري", "katdiri", "katdiri?")
_add("كندير", "kandir", "kandir?")
_add("كت-working", "katkhdem")
_add("كتخدم", "katkhdem", "katkhdem?")
_add("كنخدم", "kanakhdem", "kanakhdem?")
_add("بغيت", "bghit", "bghit?", "bghiti", "bghitu", "bghitk")
_add("بغينا", "bghina", "bghina?")
_add("مريد", "mrid", "mrid?", "mridi")
_add("مرحبا", "mrhba", "mrhba?", "salam", "salamu", "salam aleikum", "salam alaykoum")
_add("واخا", "wakha", "wakh", "wakh?", "wa5a")
_add("صافي", "safi", "safi?", "safi daba")
_add("عافاك", "3afak", "3afak?", "afak", "3afak 3tini")
_add("عندك", "3andek", "3andek?", "3andk", "andek", "3andek chi")
_add("عندنا", "3andna", "3andna?")
_add("عندو", "3andou", "3andou?", "3andu", "3andouh")
_add("عندي", "3andi", "3andi?", "3andih", "9andi")
_add("عندها", "3andha", "3andha?")
_add("عندهم", "3andhom", "3andhom?")
_add("مع", "m3a", "m3a?", "ma3a", "m3a kifach")
_add("على", "3la", "3la?", "3la 9bal", "ala", "3la 9bal mrid")
_add("من", "mn", "mn?", "min")
_add("في", "f", "f?")
_add("بلا", "bla", "bla?")
_add("هاد", "had", "had?", "had chi")
_add("هادي", "hadi", "hadi?", "hadi daba")
_add("ها", "ha", "ha?")
_add("واش", "wash")
_add("شي", "chi", "chi?", "chay", "chi wa7ed", "chi wahd")
_add("واحد", "wa7ed", "wahd", "wa7ed?", "wahed")
_add("كاين", "kayn", "kayn?", "kayn chi")
_add("ماكاين", "makayn", "makayn?", "makayn chi")
_add("نقدر", "n9der", "n9der?", "m9der", "m9der?")
_add("تقدر", "t9der", "t9der?", "t9der chi")
_add("تقدر", "t9der")
_add("ما", "ma", "ma?")
_add("إلا", "ila", "ila?", "illa", "la kan")
_add("إلا كان", "ila kan")
_add("اللي", "li", "lli", "lli?", "li howa", "lli howa", "li homa", "lli ma")
_add("التي", "lli", "lti")
_add("لي", "li")
_add("و", "w", "ou", "u", "o")
_add("ف", "f", "fa")
_add("ب", "b", "bi")
_add("ك", "k", "ki")
_add("ل", "l", "li-")
_add("هادشي", "hadchi", "hadchi?")
_add("دابا", "daba")
_add("جيت", "jit", "jit?", "geet")
_add("جات", "jat", "jat?")
_add("مشيت", "mchit", "mchit?", "mchit lyoum")
_add("رحت", "reht", "reht?", "r7t")
_add("كنت", "kent")
_add("كنسنى", "kansni")
_add("راك", "rak", "rak?", "rak dayer", "rak 3ayech")
_add("راك", "rak")
_add("واش", "wach")
_add("كيف", "kif")
_add("علا", "3la")
_add("حيت", "7it", "7it?", "7it 7it", "7it l3a9da")
_add("حتى", "7ta", "7ta?", "7it")
_add("لولا", "lola", "lola?", "9bel", "9bel ma")
_add("غير", "ghir", "ghir?", "ghi", "ghi?", "ghar")
_add("باقي", "ba9i", "ba9i?", "baki")
_add("دير", "dir", "dir?", "dair", "dair?")
_add("ديال", "dyal", "dyal?", "dial", "dyal")
_add("تاع", "t3", "t3?", "ta3", "t3 l3a9da", "t3 ma")
_add("دي", "di", "di?", "dii")
_add("داك", "dak", "dak?", "dak shi")
_add("هادو", "hadou", "hadou?")
_add("قال", "gol", "9al", "9al?", "golli", "galt", "9alt")
_add("تقول", "katgol", "katgol?", "kat9ol", "tgoul", "katgoul")
_add("سمع", "sma3", "sma3?", "smaa3")
_add("نسمع", "nsma3", "nsma3?")
_add("تسمع", "tsma3", "tsma3?")
_add("نعرف", "n3ref", "n3ref?", "ne3ref")
_add("تعرف", "t3ref", "t3ref?")
_add("نقبل", "nsma3")
_add("خليني", "khalini", "khalini?", "khallini")
_add("كفاك", "kifak", "kfak", "kifak?", "kifak 3tini")
_add("سميح", "sme7", "sme7?", "smek", "smek li", "sme7li")
_add("أهلا", "ahlan", "ahlan?", "ahlan bik", "salam")
_add("مرحبا بيك", "mrhba bik")
_add("يوم", "youm", "youm?", "lyoum")
_add("اليوم", "lyoum", "lyoum?", "al youm", "al-youm", "el youm")
_add("غدا", "ghda", "ghda?", "gda")
_add("الليلة", "lelayla", "lelila", "lahla")
_add("صباح", "sba7", "sba7?", "sbah")
_add("أمس", "ems", "ams?", "emba")
_add("الوقت", "lwa9t", "lwa9t?", "wa9t")
_add("شهر", "chhor", "chhor?", "chaher", "chhar")
_add("سنة", "snin", "snin?", "sene", "sanah")
_add("يوم", "youm")
_add("مه", "mh", "mh?")
_add("داود", "dawd")
_add("أجل", "ajl", "ajl?")
_add("حسن", "7asan", "7asan?")
_add("دقيقة", "d9i9a", "d9i9a?", "dqi9a")
_add("ثانية", "sanya", "sanyia")

# -- verbes pronominalisés /Stemmes ----------------------------------------- #
_add("كتعرف", "katt3ref")
_add("كتعلمو", "kat3almo")
_add("كتعلمو", "kat3almo")
_add("نتعلمو", "nt3almo")
_add("كنتعلمو", "kant3almo")
_add("علمنا", "3alemma", "3alema", "3allmna")
_add("تعلمنا", "t3allemna")
_add("تفهم", "tfhem", "tfhem?")
_add("نفهم", "nfhem", "nfhem?")
_add("قالوا", "9alou", "9alou?")
_add("نقول", "ngoul", "ngoul?", "n9oul")
_add("تقول", "tgoul", "tgoul?")
_add("نحب", "n7eb", "n7eb?", "nhebb")
_add("تحب", "t7eb", "t7eb?")
_add("يعطي", "y3ti", "y3ti?")
_add("نعطي", "n3ti", "n3ti?", "n3tini", "n3tik")
_add("تعطي", "t3ti", "t3ti?")
_add("كيعطي", "kay3ti")
_add("يشري", "ychri", "ychri?")
_add("نشري", "nchri", "nchri?")
_add("تسوق", "tsawq", "tsawq?")
_add("نخرج", "nkhrog", "nkhrog?")
_add("تدخل", "tkhdem")
_add("نروح", "nrouh", "nrouh?")
_add("تمشي", "tmchi", "tmchi?")
_add("نمشيو", "nmchiw", "nmchiw?")
_add("نتسنا", "ntsenna", "ntsenna?")
_add("نتسنى", "ntsenna")
_add("كيعيش", "kay3ich")
_add("عيش", "3ich", "3ich?", "3ych")
_add("سكن", "sken", "sken?", "skan")
_add("خدمة", "khdma")
_add("مكتب", "maktab", "maktab?", "mekanisme")
_add("شغل", "chghol", "chghol?", "cheghol", "chghal")
_add("الخدمة", "khdma")
_add("فلوس", "falous", "falous?", "flouss")
_add("شمن", "chmen", "chmen?", "chmoun")
_add("شنو", "chno")
_add("كيفاش", "kifach")
_add("علاش", "3lach")
_add("فين", "fin")
_add("شحال", "chhal")
_add("واش", "wach")
_add("آه", "ah")
_add("أيوه", "iyeh", "iyeh?", "iye", "ayeh")
_add("لا", "la", "la?", "là")
_add("واخا", "wakha")
_add("يالله", "yallah", "yallah?", "yallah yallah")
_add("بسم الله", "bismillah", "bismillah?")
_add("الحمد لله", "el7md llah", "el7mdllah", "lhmd llah")
_add("الله يبارك", "allah ybarak")
_add("تبارك الله", "tabarak allah")
_add("ما شاء الله", "mcha allah", "mchaw allah")
_add("الله يعلم", "allah ya3lem")
_add("بلا", "bla")
_add("بين", "beyn", "beyn?", "bain")
_add("بلا ما", "bla ma")
_add("كاع", "k3a", "k3a?", "kla3", "kol")
_add("برك", "berk", "berk?", "barak")
_add("شكل", "chekl", "chekl?", "chkal")
_add("جزء", "juz", "juz?", "j2")
_add("مرة", "marra", "marra?", "mra")

# -- locutions pieuses -------------------------------------------------------- #
_ADDITIONS = [
    ("llah", "الله"),
    ("wllah", "والله"),
    ("wallah", "والله"),
    ("llah", "لله"),
]

# --------------------------------------------------------------------------- #
# Lexique inverse (arabe -> latin)
# --------------------------------------------------------------------------- #
REVERSE_LEXICON: Dict[str, str] = {}
for _lat, _arb in LEXICON.items():
    REVERSE_LEXICON.setdefault(_arb, _lat)

# --------------------------------------------------------------------------- #
# Règles de conversion
# --------------------------------------------------------------------------- #
LATIN_DIGRAPHS: List[Tuple[str, str]] = [
    ("ch", "ش"),
    ("sh", "ش"),
    ("gh", "غ"),
    ("kh", "خ"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("ph", "ف"),
    ("ts", "ت"),
    ("dz", "ز"),
    ("ss", "س"),
    ("ll", "ل"),
    ("mm", "م"),
    ("nn", "ن"),
    ("rr", "ر"),
    ("tt", "ت"),
    ("bb", "ب"),
    ("dd", "د"),
    ("zz", "ز"),
    ("gg", "ك"),
    ("cc", "ك"),
]

LATIN_DIGITS: List[Tuple[str, str]] = [
    ("3", "ع"),
    ("9", "ق"),
    ("7", "ح"),
    ("2", "ت"),
    ("5", "خ"),
    ("6", "ش"),
    ("8", "ق"),
]

LATIN_SINGLE: List[Tuple[str, str]] = [
    ("a", "ا"),
    ("i", "ي"),
    ("u", "و"),
    ("e", "ي"),
    ("o", "و"),
]

# Translitérations de l'arabe vers le latin (conventions Darija)
ARAB_TO_LATIN_MAP: List[Tuple[str, str]] = [
    ("ش", "ch"),
    ("غ", "gh"),
    ("خ", "kh"),
    ("ث", "th"),
    ("ذ", "dh"),
    ("ظ", "dh"),
    ("ض", "d"),
    ("ص", "s"),
    ("س", "s"),
    ("ز", "z"),
    ("ر", "r"),
    ("ط", "t"),
    ("ت", "t"),
    ("د", "d"),
    ("ب", "b"),
    ("ة", "a"),
    ("ت", "t"),
    ("ث", "th"),
    ("ج", "j"),
    ("ح", "7"),
    ("خ", "kh"),
    ("ا", "a"),
    ("ى", "a"),
    ("ي", "i"),
    ("ء", "'"),
    ("ؤ", "3"),
    ("ئ", "'"),
    ("ع", "3"),
    ("ف", "f"),
    ("ق", "9"),
    ("ك", "k"),
    ("ل", "l"),
    ("م", "m"),
    ("ن", "n"),
    ("ه", "h"),
    ("و", "ou"),
    ("پ", "p"),
    ("ݣ", "3"),
    ("ڭ", "gh"),
    ("ڨ", "bb"),
    ("ڤ", "v"),
    ("ڥ", "h"),
    ("گ", "gh"),
    ("ڧ", "d"),
    ("ک", "k"),
]

REVERSE_ORDER = sorted(ARAB_TO_LATIN_MAP, key=lambda kv: -len(kv[0]))


def _arabic_only(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def detect_script(text: str) -> str:
    """Retourne 'arabic', 'latin', 'mixed' ou 'none'."""
    arabic = latin = 0
    for ch in text:
        if "\u0600" <= ch <= "\u06ff":
            arabic += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
    if arabic and latin:
        # le mélange est souvent légitime (code-switching) : on ne tranche pas
        return "mixed"
    if arabic:
        return "arabic"
    if latin:
        return "latin"
    return "none"


def _fallback_token(token: str) -> str:
    """Conversion phonétique approximative d'un mot hors lexique."""
    out = token
    for src, dst in LATIN_DIGRAPHS:
        out = out.replace(src, dst)
    for src, dst in LATIN_DIGITS:
        out = out.replace(src, dst)
    for src, dst in LATIN_SINGLE:
        out = out.replace(src, dst)
    return out


def arabizi_to_arabic(text: str) -> Tuple[str, float]:
    """Convertit une phrase latine (Arabizi) en darija en alphabet arabe.

    Retourne (texte_converti, confiance 0-1).
    """
    text = text.strip()
    if not text:
        return "", 0.0
    if _arabic_only(text):
        return text, 1.0

    tokens = re.findall(r"[\w'’]+|[^\w\s]", text, flags=re.UNICODE)
    out_tokens: List[str] = []
    lexicon_weight = 0.0
    total = 0
    unknown_tokens: List[str] = []

    for tok in tokens:
        if not tok.strip():
            continue
        if re.fullmatch(r"[^\w\s]", tok, flags=re.UNICODE):
            out_tokens.append(tok)
            continue
        low = tok.lower().strip("'’-")
        total += 1
        if low in LEXICON:
            out_tokens.append(LEXICON[low])
            lexicon_weight += 1.0
            continue
        # variantes avec suffixe : on teste le préfixe le plus long
        matched = False
        for lat, arb in LEXICON.items():
            if len(lat) >= 4 and low.startswith(lat):
                rest = low[len(lat) :]
                if rest in {"", "a", "i", "u", "e", "ou", "ha", "i?"}:
                    out_tokens.append(arb)
                    lexicon_weight += 0.8
                    matched = True
                    break
        if matched:
            continue
        # mots latins courants conservés tels quels (code-switching FR/EN)
        if re.fullmatch(r"[a-zA-Z]{2,}", low) and not re.search(r"[3579]", low):
            out_tokens.append(tok)
            lexicon_weight += 0.35
            continue
        unknown_tokens.append(tok)
        out_tokens.append(_fallback_token(low))

    converted = " ".join(out_tokens)
    confidence = lexicon_weight / total if total else 0.0
    if unknown_tokens:
        confidence *= 0.85
    return converted, round(min(confidence, 1.0), 4)


def arabic_to_arabizi(text: str) -> str:
    """Translittération arabe -> latin (conventions Darija). Machine-générée."""
    if not _arabic_only(text):
        return text
    out = text
    for arb, lat in REVERSE_ORDER:
        out = out.replace(arb, lat)
    # on repasse la nasalisation finale typical darija "chno" etc.
    out = re.sub(r"\s+", " ", out).strip()
    return out


def arabic_to_arabizi_words(text: str) -> str:
    """Translittération **mot à mot** en s'appuyant sur le lexique.

    Contrairement à `arabic_to_arabizi` (qui translittère caractère par
    caractère), cette version utilise le lexique inversé : elle produit donc
    exactement la même forme latine pour un mot donné, ce qui permet de
    comparer un texte arabe et un texte Arabizi.
    """
    if not _arabic_only(text):
        return text
    tokens = re.findall(r"[\w'’]+|[^\w\s]", text, flags=re.UNICODE)
    out: List[str] = []
    for tok in tokens:
        if not re.fullmatch(r"[\u0600-\u06ff]+", tok):
            out.append(tok)
            continue
        out.append(REVERSE_LEXICON.get(tok, arabic_to_arabizi(tok)))
    return " ".join(out)


def lexical_forms_arabic(text: str) -> List[str]:
    """Formes normalisées des mots latins connus (utilisé par le key builder)."""
    return [LEXICON[t.lower().strip("'’-")] for t in re.findall(r"[\w']+", text) if t.lower().strip("'’-") in LEXICON]
