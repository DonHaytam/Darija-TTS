"""Tests de la politique de normalisation de la darija."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.text.normalize import (  # noqa: E402
    expand_numbers,
    fold_text,
    normalize_digits,
    normalize_text,
    strip_tashkeel,
)
from darija_tts.text.arabizi import arabic_to_arabizi, arabizi_to_arabic, detect_script  # noqa: E402

CFG = {
    "canonical_script": "arabic",
    "keep_arabizi": True,
    "strip_tashkeel_in_tts": True,
    "unify_alef": True,
    "unify_alif_maqsura": True,
    "unify_ta_marbuta": True,
    "unify_hamza_on_line": True,
    "remove_tatweel": True,
    "convert_digits": True,
    "expand_numbers_in_tts": True,
    "expand_symbols_in_tts": True,
    "keep_terminal_punctuation": True,
    "dedup_fold_level": "medium",
    "arabizi_conversion_min_confidence": 0.5,
}


def test_detect_script():
    assert detect_script("شنو كدير؟") == "arabic"
    assert detect_script("Chno katdir?") == "latin"
    assert detect_script("") == "none"


def test_normalize_keeps_original_and_produces_tts():
    res = normalize_text("شنو كدير؟", CFG)
    assert res.text_original == "شنو كدير؟"
    assert res.text_normalized
    assert res.text_tts
    assert res.script == "arabic"
    assert res.norm_confidence == 1.0


def test_arabizi_is_converted_to_arabic_script():
    res = normalize_text("Chno katdir daba?", CFG)
    assert res.script == "latin"
    assert res.text_normalized.strip() != ""
    assert any("\u0600" <= c <= "\u06ff" for c in res.text_normalized)
    assert res.text_arabizi == "Chno katdir daba?"


def test_cross_script_variants_share_the_same_key():
    """Les variantes transcriptuelles d'une même phrase doivent tomber dans
    la même clé de déduplication (évite de traiter « كدير » et « كتدير »
    comme deux phrases différentes)."""
    a = normalize_text("شنو كتدير؟", CFG)
    b = normalize_text("Chno katdir?", CFG)
    assert a.text_key_roman == b.text_key_roman


def test_person_prefix_variants_are_merged():
    """« كدير » / « كتدير » / « كندير » = même action -> même clé."""
    a = normalize_text("شنو كدير؟", CFG)
    b = normalize_text("شنو كتدير؟", CFG)
    c = normalize_text("شنو كندير؟", CFG)
    assert a.text_key == b.text_key == c.text_key
    assert a.text_key_roman == b.text_key_roman == c.text_key_roman


def test_unification_of_letter_variants():
    a = normalize_text("إللى", CFG)
    b = normalize_text("اللي", CFG)
    assert fold_text(a.text_normalized, "medium") == fold_text(b.text_normalized, "medium")


def test_tatweel_and_tashkeel_removed():
    res = normalize_text("شــنو كَدير؟", CFG)
    assert "\u0640" not in res.text_normalized
    assert strip_tashkeel(res.text_tts) == res.text_tts


def test_digits_are_normalized():
    assert normalize_digits("٢٠٢٤") == "2024"
    res = normalize_text("عندي 2024 درهم", CFG)
    assert "2024" in res.text_normalized
    # en TTS les nombres sont dépliés en mots
    assert "درهم" in res.text_tts
    assert "2024" not in res.text_tts


def test_number_expansion():
    assert "ثلاثة" in expand_numbers("3")
    assert "مائة" in expand_numbers("100")


def test_number_expansion_large_values_do_not_crash():
    from darija_tts.text.normalize import _int_to_arabic

    for n in (20, 90, 999, 10_000, 99_999, 1_000_000, 1_000_000_000):
        out = _int_to_arabic(n)
        assert out and "None" not in out
    assert _int_to_arabic(21) == "واحد وعشرون"
    assert _int_to_arabic(99) == "تسعة وتسعون"


def test_arabizi_roundtrip_is_stable():
    arabic, conf = arabizi_to_arabic("Chno katdir?")
    assert conf > 0
    latin = arabic_to_arabizi(arabic)
    assert latin
    assert any(c.isalpha() for c in latin)


def test_mixed_script_is_flagged():
    res = normalize_text("غدا نشوف le match", CFG)
    assert "mixed_script" in res.flags


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
