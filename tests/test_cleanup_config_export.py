"""Tests for the cleanup: canonical config + license-independent export."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.config import load_config, DEFAULT_CONFIG_NAME  # noqa: E402
from darija_tts.pipeline import stage_export  # noqa: E402


def test_default_config_name_is_pipeline():
    assert DEFAULT_CONFIG_NAME == "pipeline.yaml"


def test_canonical_config_loads_and_paths_resolve(tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    (cfg_dir / "pipeline.yaml").write_text(
        "paths:\n"
        "  root: \".\"\n"
        "  metadata: \"data/processed/metadata.csv\"\n"
        "  speakers: \"data/processed/speakers.csv\"\n"
        "  reports: \"reports\"\n"
        "  final_export: \"outputs/tts_final\"\n"
        "export:\n"
        "  require_verified_license: false\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "reports").mkdir()
    (tmp_path / "outputs" / "tts_final").mkdir(parents=True)
    cfg = load_config(str(cfg_dir / "pipeline.yaml"), root=str(tmp_path))
    assert cfg.path("metadata") == (tmp_path / "data" / "processed" / "metadata.csv").resolve()
    assert cfg.path("final_export") == (tmp_path / "outputs" / "tts_final").resolve()
    assert cfg.get("export.require_verified_license") is False


def test_export_without_license_verification(tmp_path):
    root = tmp_path
    (root / "data" / "processed").mkdir(parents=True)
    (root / "reports").mkdir()
    (root / "outputs" / "tts_final").mkdir(parents=True)
    (root / "configs").mkdir()

    # minimal metadata: one technically valid row, unverified license
    meta = root / "data" / "processed" / "metadata.csv"
    with meta.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "text_tts", "audio_path", "speaker_id", "data_type",
                    "is_synthetic", "tts_ready", "duration", "source", "license",
                    "license_verified", "split", "review_status", "review_flags"])
        w.writerow(["row1", "شنو كاير", "a.wav", "", "public_dataset", "false",
                    "true", "2.0", "dvoice_darija", "CC0-1.0", "false", "train",
                    "approved", ""])
    # empty speakers.csv
    (root / "data" / "processed" / "speakers.csv").write_text(
        "speaker_id,consent_status\n", encoding="utf-8")

    cfg_dir = root / "configs"
    (cfg_dir / "pipeline.yaml").write_text(
        "paths:\n"
        "  root: \".\"\n"
        "  metadata: \"data/processed/metadata.csv\"\n"
        "  speakers: \"data/processed/speakers.csv\"\n"
        "  reports: \"reports\"\n"
        "  final_export: \"outputs/tts_final\"\n"
        "export:\n"
        "  require_signed_consent: true\n"
        "  accepted_consent_statuses: [\"signed\"]\n"
        "  exclude_synthetic: false\n"
        "  require_publish_allowed: false\n"
        "  require_tts_ready: true\n"
        "  max_utterance_duration: 15.0\n"
        "  require_verified_license: false\n",
        encoding="utf-8",
    )

    cfg = load_config(str(cfg_dir / "pipeline.yaml"), root=str(root))
    res = stage_export(cfg)
    assert res["n_samples"] == 1
    assert (root / "outputs" / "tts_final" / "dataset.csv").exists()
    # license metadata preserved
    import csv as _csv
    with (root / "outputs" / "tts_final" / "dataset.csv").open(encoding="utf-8-sig") as fh:
        rows = list(_csv.DictReader(fh))
    assert rows[0]["license"] == "CC0-1.0"
    assert rows[0]["source"] == "dvoice_darija"
    # license warning report generated (unverified source)
    assert (root / "reports" / "license_warnings.csv").exists()
    # blocked by consent still works: a human row without consent should be blocked
    # (covered by n_blocked_by_consent in a separate scenario)