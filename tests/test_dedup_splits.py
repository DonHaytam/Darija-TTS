"""Tests de déduplication, splits et fuite de données."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.dedup.dedup import Deduplicator  # noqa: E402
from darija_tts.splits.make_splits import check_leakage, make_splits  # noqa: E402
from darija_tts.text.normalize import normalize_text  # noqa: E402

CFG = {
    "dedup_fold_level": "medium",
    "arabizi_conversion_min_confidence": 0.5,
}


def _norm(text: str):
    return normalize_text(text, CFG)


def test_exact_text_duplicate_is_detected():
    d = Deduplicator({"fuzzy_threshold": 0.9})
    n1, n2 = _norm("شنو كاير اليوم؟"), _norm("شنو كاير اليوم؟")
    d.add("a", n1.text_normalized, n1.text_key, n1.text_key_roman, speaker_id="spk1")
    d.add("b", n2.text_normalized, n2.text_key, n2.text_key_roman, speaker_id="spk1")
    result = d.run()
    assert len(result.groups) == 1
    assert result.groups[0].reason.startswith("exact_text")
    assert set(result.groups[0].member_ids) == {"a", "b"}


def test_same_text_different_speakers_is_still_a_group():
    d = Deduplicator({"fuzzy_threshold": 0.9})
    n1, n2 = _norm("واش كاتحب؟"), _norm("واش كاتحب؟")
    d.add("a", n1.text_normalized, n1.text_key, n1.text_key_roman, speaker_id="spk1")
    d.add("b", n2.text_normalized, n2.text_key, n2.text_key_roman, speaker_id="spk2")
    result = d.run()
    assert result.groups and result.groups[0].extra["n_speakers"] == 2


def test_near_duplicate_is_detected():
    d = Deduplicator({"fuzzy_threshold": 0.75, "minhash_perms": 64, "band_size": 16})
    n1 = _norm("غدا غادي نشوفو بعضياتنا فالساحة ديال النخيل")
    n2 = _norm("غدا غادي نشوفو بعضياتنا فالساحة ديال النخل")
    d.add("a", n1.text_normalized, n1.text_key, n1.text_key_roman)
    d.add("b", n2.text_normalized, n2.text_key, n2.text_key_roman)
    result = d.run()
    assert any(g.reason == "near_duplicate_text" for g in result.groups)


def test_speaker_disjoint_split():
    rows = []
    for spk in ("spk1", "spk2", "spk3", "spk4", "spk5", "spk6"):
        for i in range(20):
            rows.append({
                "id": f"{spk}_{i:03d}",
                "speaker_id": spk,
                "duration": 2.0,
                "data_type": "human_recording",
                "text_normalized": f"جملة رقم {i} ديال {spk}",
            })
    res = make_splits(rows, {"strategy": "speaker_disjoint", "train": 0.8,
                              "validation": 0.1, "test": 0.1,
                              "min_speakers_per_split": 2,
                              "min_utterances_per_speaker": 5})
    seen: dict[str, str] = {}
    for row in rows:
        split = res.assignments[row["id"]]
        if row["speaker_id"] in seen:
            assert seen[row["speaker_id"]] == split, "un locuteur ne doit être que dans un split"
        seen[row["speaker_id"]] = split
    assert set(res.assignments.values()) == {"train", "validation", "test"}


def test_leakage_detection_of_shared_speaker():
    rows = [
        {"id": "a", "speaker_id": "spk1", "split": "train", "text_normalized": "جملة"},
        {"id": "b", "speaker_id": "spk1", "split": "test", "text_normalized": "جملة أخرى"},
    ]
    rep = check_leakage(rows, {"leakage_similarity_threshold": 0.85})
    assert rep.speaker_overlap
    assert not rep.ok


def test_leakage_detection_of_identical_audio():
    rows = [
        {"id": "a", "speaker_id": "spk1", "split": "train", "text_normalized": "x",
         "audio_md5": "deadbeef"},
        {"id": "b", "speaker_id": "spk2", "split": "test", "text_normalized": "y",
         "audio_md5": "deadbeef"},
    ]
    rep = check_leakage(rows, {})
    assert rep.audio_overlap
    assert not rep.ok


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
