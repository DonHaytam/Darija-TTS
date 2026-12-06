"""Tests d'integrite de la release v2.0.0 et de non-regression de v1.0.0."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs" / "tts_v2"
SPLITS = ROOT / "outputs" / "splits_v2"
V1 = ROOT / "outputs" / "tts_final"

V1_COLUMNS = [
    "sample_id", "audio_path", "source", "source_id", "dataset_split",
    "text_original", "text_normalized", "text_tts", "text_arabizi", "language",
    "dialect", "text_verified", "transcription_status", "audio_format",
    "sample_rate", "channels", "duration_seconds", "audio_quality",
    "audio_quality_status", "audio_status", "speaker_id", "speaker_description",
    "speaker_gender", "speaker_age_range", "speaker_accent", "speaker_region",
    "speaker_voice_characteristics", "speaker_metadata_status", "source_name",
    "source_url", "license", "license_status", "attribution", "collection_date",
    "review_status", "quality_flags", "duplicate_status", "tts_ready",
    "exclusion_reason",
]
EXTRA_COLUMNS = [
    "consent_status", "license_url", "access_conditions", "source_dataset",
    "source_row", "source_audio_path", "video_id", "speaker_group",
    "audio_sha256", "text_hash", "validation_status", "rejection_reason",
    "transcription_source",
]
ENRICH_COLUMNS = [
    "acoustic_status", "acoustic_pitch_mean_hz", "acoustic_pitch_std_hz",
    "acoustic_pitch_median_hz", "acoustic_pitch_iqr_hz",
    "acoustic_voiced_ratio", "acoustic_rms_dbfs", "acoustic_peak_dbfs",
    "acoustic_silence_ratio", "acoustic_clipping_ratio",
    "acoustic_speaking_rate_wps", "acoustic_word_count", "acoustic_method",
    "speaker_metadata_confidence", "speaker_metadata_provenance",
]
PROFILE_COLUMNS = [
    "speaker_id", "speaker_group", "source", "source_speaker_id",
    "speaker_gender", "speaker_age_range", "speaker_region", "speaker_accent",
    "voice_pitch_mean", "voice_pitch_std", "speaking_rate",
    "voice_characteristics", "utterance_count", "total_duration_seconds",
    "metadata_confidence", "metadata_provenance", "verification_status",
    "acoustic_utterances", "acoustic_method",
]


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader), list(reader.fieldnames or [])


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def meta():
    rows, cols = read_csv(V2 / "metadata.csv")
    return rows, cols


@pytest.mark.data
def test_v2_release_files_exist():
    for name in (
        "metadata.csv", "speakers.csv", "speaker_profiles.csv",
        "speaker_groups.csv", "manifest.jsonl", "statistics.json",
        "dataset_version.json", "checksums.json", "NOTICE.md",
    ):
        assert (V2 / name).is_file(), f"fichier manquant: {name}"
    assert (V2 / "audio").is_dir()
    for split in ("train", "validation", "test"):
        assert (SPLITS / f"{split}.csv").is_file()


@pytest.mark.data
def test_v2_metadata_schema(meta):
    rows, cols = meta
    assert cols == V1_COLUMNS + EXTRA_COLUMNS + ENRICH_COLUMNS
    assert len(cols) == 67
    ids = [r["sample_id"] for r in rows]
    assert len(ids) == len(set(ids)), "sample_id dupliques"
    assert len(rows) > 4745, "v2 doit contenir plus que v1"


@pytest.mark.data
def test_v2_metadata_required_fields(meta):
    rows, _ = meta
    for r in rows:
        for field in ("sample_id", "audio_path", "source", "text_original",
                      "text_tts", "duration_seconds", "speaker_id", "license",
                      "license_status", "speaker_group"):
            assert r[field] != "", f"{field} vide pour {r['sample_id']}"


@pytest.mark.data
def test_v2_text_normalization_present(meta):
    rows, _ = meta
    for r in rows:
        assert r["text_normalized"].strip(), r["sample_id"]
        assert r["text_tts"].strip(), r["sample_id"]


@pytest.mark.data
def test_v2_duration_bounds(meta):
    rows, _ = meta
    for r in rows:
        d = float(r["duration_seconds"])
        assert 0.55 <= d <= 15.05, (r["sample_id"], d)


@pytest.mark.data
def test_v2_audio_files_exist(meta):
    rows, _ = meta
    files = {p.name for p in (V2 / "audio").glob("*.wav")}
    expected = {f"{r['sample_id']}.wav" for r in rows}
    assert files == expected, (
        f"orphelins={len(files - expected)} manquants={len(expected - files)}"
    )


@pytest.mark.data
def test_v2_audio_readable_sample(meta):
    rows, _ = meta
    rng = random.Random(1234)
    sample = rng.sample(rows, min(300, len(rows)))
    for r in sample:
        path = ROOT / r["audio_path"]
        info = sf.info(str(path))
        assert info.samplerate == 16000, (r["sample_id"], info.samplerate)
        assert info.channels == 1, (r["sample_id"], info.channels)
        assert info.subtype == "PCM_16", (r["sample_id"], info.subtype)
        duration = info.frames / info.samplerate
        assert abs(duration - float(r["duration_seconds"])) < 0.05, r["sample_id"]


@pytest.mark.data
def test_v2_no_duplicate_audio(meta):
    rows, _ = meta
    hashes = [r["audio_sha256"] for r in rows]
    assert all(hashes)
    assert len(hashes) == len(set(hashes))


@pytest.mark.data
def test_v2_no_duplicate_text(meta):
    rows, _ = meta
    hashes = [r["text_hash"] for r in rows]
    assert all(hashes)
    assert len(hashes) == len(set(hashes))


@pytest.mark.data
def test_v2_manifest_matches_metadata(meta):
    rows, _ = meta
    manifest = read_jsonl(V2 / "manifest.jsonl")
    assert len(manifest) == len(rows)
    by_id = {r["sample_id"]: r for r in rows}
    for m in manifest:
        r = by_id[m["sample_id"]]
        assert m["audio_sha256"] == r["audio_sha256"]
        assert abs(float(m["duration_seconds"]) - float(r["duration_seconds"])) < 1e-6
        assert m["speaker_group"] == r["speaker_group"]
        assert m["audio_path"] == r["audio_path"]
        assert m["acoustic"]["status"] == r["acoustic_status"]
        assert m["acoustic"]["method"] == r["acoustic_method"]
        assert m["speaker_metadata"]["confidence"] == r["speaker_metadata_confidence"]
    assert {m["sample_id"] for m in manifest} == set(by_id)


@pytest.mark.data
def test_v2_checksums():
    checksums = json.loads((V2 / "checksums.json").read_text(encoding="utf-8"))
    assert checksums
    for rel, expected in checksums.items():
        path = ROOT / rel
        assert path.is_file(), f"checksum orphelin: {rel}"
        assert sha256_file(path) == expected, f"checksum invalide: {rel}"


@pytest.mark.data
def test_v2_statistics_consistent(meta):
    rows, _ = meta
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    assert stats["total_utterances"] == len(rows)
    total = sum(float(r["duration_seconds"]) for r in rows)
    assert abs(stats["total_duration_seconds"] - total) < 0.5
    assert sum(stats["sources"].values()) == len(rows)
    assert sum(stats["quality"].values()) == len(rows)
    assert sum(stats["validation_status"].values()) == len(rows)
    assert abs(sum(stats["source_hours"].values()) - total / 3600) < 0.01
    assert sum(v["utterances"] for v in stats["speakers"].values()) == len(rows)


@pytest.mark.data
def test_v2_speakers_file_consistent(meta):
    rows, _ = meta
    speakers, cols = read_csv(V2 / "speakers.csv")
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    assert len(speakers) == stats["num_speakers"]
    assert sum(int(s["num_utterances"]) for s in speakers) == len(rows)
    for s in speakers:
        assert s["consent_status"] in {
            "not_applicable_public_dataset", "pending_documented_consent",
            "documented", "unknown",
        }
    ids = {r["speaker_id"] for r in rows}
    assert {s["speaker_id"] for s in speakers} == ids


@pytest.mark.data
def test_v2_speaker_profiles_consistent(meta):
    rows, _ = meta
    profiles, cols = read_csv(V2 / "speaker_profiles.csv")
    assert cols == PROFILE_COLUMNS
    by_id = {p["speaker_id"]: p for p in profiles}
    assert len(by_id) == len(profiles)
    assert set(by_id) == {r["speaker_id"] for r in rows}
    counts = Counter(r["speaker_id"] for r in rows)
    durations = defaultdict(float)
    for r in rows:
        durations[r["speaker_id"]] += float(r["duration_seconds"])
    for speaker_id, p in by_id.items():
        assert int(p["utterance_count"]) == counts[speaker_id], speaker_id
        assert abs(float(p["total_duration_seconds"]) - durations[speaker_id]) < 0.5
        assert p["metadata_confidence"] in {
            "source_provided_unverified", "group_only_not_identity",
            "not_provided", "unknown",
        }
        assert p["verification_status"] in {
            "source_label_unverified", "not_verified", "unknown",
        }
        assert p["acoustic_method"] == "nccf_fft_40ms_10ms_60-400Hz_v1"
    unknown = by_id["unknown"]
    assert unknown["metadata_confidence"] == "not_provided"
    assert unknown["speaker_gender"] == "unknown"
    assert unknown["speaker_region"] == "unknown"
    assert unknown["verification_status"] == "not_verified"


@pytest.mark.data
def test_v2_speaker_groups_consistent(meta):
    rows, _ = meta
    groups, cols = read_csv(V2 / "speaker_groups.csv")
    assert cols == PROFILE_COLUMNS
    by_group = {g["speaker_group"]: g for g in groups}
    assert len(by_group) == len(groups)
    assert set(by_group) == {r["speaker_group"] for r in rows}
    counts = Counter(r["speaker_group"] for r in rows)
    durations = defaultdict(float)
    speakers = defaultdict(set)
    for r in rows:
        durations[r["speaker_group"]] += float(r["duration_seconds"])
        speakers[r["speaker_group"]].add(r["speaker_id"])
    for group, g in by_group.items():
        assert int(g["utterance_count"]) == counts[group], group
        assert abs(float(g["total_duration_seconds"]) - durations[group]) < 0.5
        assert len(speakers[group]) == 1, group
        assert g["speaker_id"] == next(iter(speakers[group]))
    assert sum(int(g["utterance_count"]) for g in groups) == len(rows)


@pytest.mark.data
def test_v2_acoustic_values_sane(meta):
    rows, _ = meta
    statuses = {
        "ok", "low_voiced", "no_voiced_frames", "too_short",
        "decode_error", "missing_audio", "empty_audio",
    }
    pitched = {"ok", "low_voiced"}
    for r in rows:
        assert r["acoustic_status"] in statuses, r["sample_id"]
        assert r["acoustic_method"] == "nccf_fft_40ms_10ms_60-400Hz_v1"
        if r["acoustic_status"] in pitched:
            f0 = float(r["acoustic_pitch_median_hz"])
            assert 60.0 <= f0 <= 400.0, (r["sample_id"], f0)
            assert float(r["acoustic_pitch_std_hz"]) >= 0.0
            assert 0.0 <= float(r["acoustic_voiced_ratio"]) <= 1.0
        else:
            assert r["acoustic_pitch_median_hz"] == "", r["sample_id"]
        if r["acoustic_status"] not in {"decode_error", "missing_audio", "empty_audio"}:
            assert 0.0 <= float(r["acoustic_silence_ratio"] or 0) <= 1.0
            assert 0.0 <= float(r["acoustic_clipping_ratio"] or 0) <= 1.0
            assert float(r["acoustic_rms_dbfs"]) <= 0.0
        if r["acoustic_word_count"]:
            assert int(r["acoustic_word_count"]) > 0
            assert float(r["acoustic_speaking_rate_wps"]) > 0.0


@pytest.mark.data
def test_v2_no_invented_speakers(meta):
    rows, _ = meta
    v1_rows, _ = read_csv(V1 / "metadata.csv")
    allowed = {r["speaker_id"] for r in v1_rows} | {"unknown"}
    assert {r["speaker_id"] for r in rows} <= allowed
    for r in rows:
        if r["speaker_metadata_confidence"] == "not_provided":
            assert r["speaker_gender"] == "unknown", r["sample_id"]
            assert r["speaker_region"] == "unknown", r["sample_id"]
            assert r["speaker_accent"] == "unknown", r["sample_id"]


@pytest.mark.data
def test_v2_enrichment_documented(meta):
    rows, cols = meta
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    version = json.loads((V2 / "dataset_version.json").read_text(encoding="utf-8"))
    assert stats["num_columns"] == len(cols) == 67
    assert stats["columns"] == cols
    assert version["num_columns"] == len(cols)
    assert version["speaker_metadata_enrichment"]["new_columns"] == ENRICH_COLUMNS
    assert version["speaker_metadata_enrichment"]["identity_inference_from_voice"] is False
    descriptions = version["speaker_metadata_enrichment"]["column_descriptions"]
    assert set(descriptions) == set(ENRICH_COLUMNS)
    assert all(descriptions.values())
    assert stats["speaker_metadata"]["profiles"] == len(
        read_csv(V2 / "speaker_profiles.csv")[0]
    )
    assert stats["speaker_metadata"]["speaker_groups"] == len(
        read_csv(V2 / "speaker_groups.csv")[0]
    )


def test_v2_splits_unchanged():
    frozen = json.loads((SPLITS / "split_checksums.json").read_text(encoding="utf-8"))
    assert set(frozen) == {
        "train.csv", "validation.csv", "test.csv", "split_statistics.json",
    }
    for name, entry in frozen.items():
        assert sha256_file(SPLITS / name) == entry["sha256"], name


@pytest.mark.data
def test_v2_version_consistent(meta):
    rows, _ = meta
    stats = json.loads((V2 / "statistics.json").read_text(encoding="utf-8"))
    version = json.loads((V2 / "dataset_version.json").read_text(encoding="utf-8"))
    assert version["version"] == "darija-tts-v2.0.0"
    assert version["baseline"] == "darija-tts-v1.0.0"
    assert version["total_utterances"] == len(rows) == stats["total_utterances"]
    assert version["num_sources"] == stats["num_sources"]
    assert version["frozen"] is True


@pytest.mark.data
def test_v2_consent_and_license_fields(meta):
    rows, _ = meta
    allowed = {"not_applicable_public_dataset", "pending_documented_consent",
               "documented", "unknown"}
    for r in rows:
        assert r["consent_status"] in allowed, r["sample_id"]
        assert r["license"].strip(), r["sample_id"]
        assert r["license_status"].strip(), r["sample_id"]
        assert r["access_conditions"].strip(), r["sample_id"]


@pytest.mark.data
def test_v2_source_text_flag_consistency(meta):
    rows, _ = meta
    for r in rows:
        if r["transcription_source"] == "source_subtitles":
            assert r["text_verified"] == "false", r["sample_id"]
        if r["validation_status"] == "accepted_v1":
            assert r["text_verified"] == "true", r["sample_id"]


@pytest.mark.data
def test_v2_v1_rows_preserved(meta):
    rows, _ = meta
    v1_rows, _ = read_csv(V1 / "metadata.csv")
    by_id = {r["sample_id"]: r for r in rows}
    assert len(v1_rows) == 4745
    for r in v1_rows:
        assert r["sample_id"] in by_id
        assert by_id[r["sample_id"]]["text_original"] == r["text_original"]


@pytest.mark.data
def test_v2_splits_cover_all_once(meta):
    rows, _ = meta
    seen = []
    for split in ("train", "validation", "test"):
        part, cols = read_csv(SPLITS / f"{split}.csv")
        assert part
        seen.extend(r["sample_id"] for r in part)
    assert len(seen) == len(set(seen))
    assert set(seen) == {r["sample_id"] for r in rows}


@pytest.mark.data
def test_v2_splits_are_disjoint(meta):
    rows, _ = meta
    groups = {}
    audio = {}
    text = {}
    known = {}
    for split in ("train", "validation", "test"):
        part, _ = read_csv(SPLITS / f"{split}.csv")
        groups[split] = {r["speaker_group"] for r in part}
        audio[split] = {r["audio_sha256"] for r in part}
        text[split] = {r["text_hash"] for r in part}
        known[split] = {
            r["speaker_id"] for r in part
            if r["speaker_id"] not in ("", "unknown")
        }
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not (groups[a] & groups[b]), f"groupe partage {a}/{b}"
        assert not (audio[a] & audio[b]), f"audio partage {a}/{b}"
        assert not (text[a] & text[b]), f"texte partage {a}/{b}"
        assert not (known[a] & known[b]), f"locuteur identifie partage {a}/{b}"


def test_v2_splits_ratios():
    stats = json.loads((SPLITS / "split_statistics.json").read_text(encoding="utf-8"))
    total = sum(s["samples"] for s in stats["splits"].values())
    shares = {k: v["samples"] / total for k, v in stats["splits"].items()}
    assert 0.70 <= shares["train"] <= 0.90, shares
    assert 0.05 <= shares["validation"] <= 0.15, shares
    assert 0.05 <= shares["test"] <= 0.15, shares
    assert stats["checks"]["sample_overlap"] == 0
    assert stats["checks"]["speaker_group_overlap"] == 0
    assert stats["checks"]["audio_sha256_overlap"] == 0
    assert stats["checks"]["text_hash_overlap"] == 0


@pytest.mark.data
def test_v1_release_unchanged():
    checksums = json.loads((V1 / "checksums.json").read_text(encoding="utf-8"))
    assert checksums
    for rel, expected in checksums.items():
        path = ROOT / rel
        assert path.is_file(), f"fichier v1 manquant: {rel}"
        assert sha256_file(path) == expected, f"v1 modifie: {rel}"
    v1_rows, _ = read_csv(V1 / "metadata.csv")
    assert len(v1_rows) == 4745
