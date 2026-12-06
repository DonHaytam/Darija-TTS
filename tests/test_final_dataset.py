"""Validation tests for the canonical final dataset."""
from __future__ import annotations
import pytest
import csv, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "tts_final"

@pytest.mark.data
def test_metadata_exists_and_schema():
    p = OUT / "metadata.csv"
    assert p.exists()
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    assert len(rows) == 4745
    required = ["sample_id","audio_path","text_normalized","speaker_id","duration_seconds","license","license_status"]
    for r in rows:
        for k in required:
            assert k in r
        assert (r["text_normalized"] or "").strip()
        assert (r["audio_path"] or "").strip()

@pytest.mark.data
def test_audio_files_exist():
    rows = list(csv.DictReader(open(OUT / "metadata.csv", encoding="utf-8-sig")))
    missing = 0
    for r in rows:
        if not (ROOT / r["audio_path"]).exists():
            missing += 1
    assert missing == 0, "%d missing audio" % missing

def test_splits_counts():
    for name, exp in [("train",2467),("validation",1440),("test",838)]:
        rows = list(csv.DictReader(open(ROOT/"outputs"/"splits"/(name+".csv"), encoding="utf-8-sig")))
        assert len(rows) == exp

def test_no_sample_overlap_across_splits():
    ids = set()
    for name in ["train","validation","test"]:
        rows = list(csv.DictReader(open(ROOT/"outputs"/"splits"/(name+".csv"), encoding="utf-8-sig")))
        for r in rows:
            assert r["sample_id"] not in ids
            ids.add(r["sample_id"])

@pytest.mark.data
def test_statistics_match():
    stats = json.load(open(OUT / "statistics.json", encoding="utf-8"))
    rows = list(csv.DictReader(open(OUT / "metadata.csv", encoding="utf-8-sig")))
    assert stats["total_utterances"] == len(rows)
    assert stats["total_utterances"] == 4745

@pytest.mark.data
def test_speakers_csv():
    rows = list(csv.DictReader(open(OUT / "speakers.csv", encoding="utf-8-sig")))
    assert len(rows) == 8
    assert all(r["speaker_id"] for r in rows)