"""Construit une banque de prompts à partir des transcriptions RÉELLES
collectées (corpus publics) et du jeu de départ.

Les transcriptions des corpus publics (Dvoice, adiren7) sont de la darija
authentique : découpées en phrases et filtrées, elles donnent des prompts
beaucoup plus naturels que des traductions littérales.

Filtres appliqués :
  * 3 à 14 mots, 15 à 130 caractères ;
  * au moins 2 lettres arabes ;
  * rejet des fragments (débutant par « و », « ب », « ف », « ل », « ك », « س »,
    une virgule isolée, un deux-points final) ;
  * rejet des phrases majoritairement en latin (code-switching excessif) ;
  * déduplication par clé de texte normalisé.

Usage :
    python scripts/build_prompt_bank.py --root D:\\\\darija-tts\\data
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.text.normalize import fold_text  # noqa: E402
from darija_tts.text.tokenize import sentence_types, tokens_folded  # noqa: E402
from darija_tts.utils import LOG, ensure_dir, read_csv, write_csv  # noqa: E402

FRAGMENT_START = ("و", "ب", "ف", "ل", "ك", "س", "م", "ه", "ي", "ت", "ن",
                  "و،", "و.", "،", "-")
LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
ARABIC_LETTER = re.compile(r"[\u0600-\u06ff]")

PROMPT_COLUMNS = ["prompt_id", "category", "style", "text", "target_min_s",
                  "target_max_s", "notes"]


def split_arabic_sentences(text: str) -> list[str]:
    """Découpe en phrases en tenant compte de la ponctuation arabe."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?؟])\s+|\n+", text)
    out = []
    for part in parts:
        part = part.strip()
        if part:
            out.append(part)
    return out


def acceptable(sentence: str, min_words: int, max_words: int,
               min_chars: int, max_chars: int, max_latin_ratio: float) -> bool:
    s = sentence.strip()
    if not (min_chars <= len(s) <= max_chars):
        return False
    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if len(ARABIC_LETTER.findall(s)) < 4:
        return False
    if s.endswith(":") or s.endswith("،") or "==" in s:
        return False
    if any(s.startswith(f) for f in FRAGMENT_START):
        return False
    latin = len(LATIN_WORD.findall(s))
    if latin and latin / max(len(words), 1) > max_latin_ratio:
        return False
    # ne pas garder les phrases qui ne sont qu'une suite de ponctuation
    if not any(c.isalpha() for c in s):
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="D:/darija-tts-data")
    ap.add_argument("--out", default=None, help="CSV de sortie")
    ap.add_argument("--merge", action="store_true",
                    help="fusionner avec resources/seed_prompts.csv")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=14)
    ap.add_argument("--min-chars", type=int, default=15)
    ap.add_argument("--max-chars", type=int, default=130)
    ap.add_argument("--max-latin-ratio", type=float, default=0.34)
    args = ap.parse_args()

    root = Path(args.root)
    manifests = sorted((root / "raw" / "public_datasets").glob("*/manifest.csv"))
    if not manifests:
        LOG.error("aucun manifeste public trouvé sous %s", root / "raw/public_datasets")
        return 2

    seen: set[str] = set()
    rows: list[dict] = []
    counter = Counter()
    per_source = Counter()

    for manifest in manifests:
        source = manifest.parent.name
        for raw in read_csv(manifest):
            text = raw.get("text_original") or ""
            for sentence in split_arabic_sentences(text):
                if not acceptable(sentence, args.min_words, args.max_words,
                                  args.min_chars, args.max_chars,
                                  args.max_latin_ratio):
                    continue
                key = fold_text(sentence, "medium")
                if key in seen:
                    counter["doublon"] += 1
                    continue
                seen.add(key)
                types = sentence_types(sentence)
                category = "statement"
                for t in ("question", "negation", "command", "exclamation"):
                    if t in types:
                        category = t
                        break
                counter[category] += 1
                per_source[source] += 1
                rows.append({
                    "prompt_id": f"pb_{len(rows):05d}",
                    "category": category,
                    "style": "conversational",
                    "text": sentence,
                    "target_min_s": "1.2",
                    "target_max_s": "8.0",
                    "notes": f"source={source}",
                })

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent / "resources" / "seed_prompts_expansion.csv")
    ensure_dir(out_path.parent)
    write_csv(out_path, rows, PROMPT_COLUMNS)
    LOG.info("banque de prompts enrichie : %d phrases -> %s", len(rows), out_path)

    stats = [{"category": k, "count": v} for k, v in counter.most_common()]
    write_csv(root / "reports" / "prompt_bank_stats.csv", stats)

    if args.merge:
        base = Path(__file__).resolve().parent.parent / "resources" / "seed_prompts.csv"
        existing = read_csv(base)
        merged = existing + rows
        write_csv(base, merged, PROMPT_COLUMNS)
        LOG.info("jeu de prompts fusionné : %d entrées", len(merged))

    print(f"phrases retenues : {len(rows)}")
    print(f"par catégorie    : {dict(counter.most_common())}")
    print(f"par source       : {dict(per_source.most_common())}")
    print(f"fichier          : {out_path}")
    for row in rows[:5]:
        print("   -", row["text"][:90])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
