"""Colab dataset builder: mms_ok-only rows, test split never written, 16 kHz audio copied, text = model_text."""
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "colab"))
import prepare_colab_dataset as B  # noqa: E402


def test_build_writes_only_mms_ok_train_and_validation(tmp_path):
    # synthetic fixture: 16 kHz mono wavs + metadata with the columns build() reads
    audio = tmp_path / "audio_root"
    (audio / "data").mkdir(parents=True)
    rows = []
    for i, (split, ok) in enumerate([("train", "True"), ("validation", "True"), ("test", "True"), ("train", "False")]):
        rel = f"data/clip{i}.wav"
        sf.write(audio / rel, np.zeros(1600, dtype="float32"), 16000, subtype="PCM_16")
        rows.append({"recording_id": f"rec{i}", "audio_path": rel, "split": split, "mms_ok": ok, "model_text": f"text {i}"})
    meta = tmp_path / "meta.csv"
    with open(meta, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    counts = B.build(meta, audio, tmp_path / "out")
    assert counts["train"]["rows"] + counts["validation"]["rows"] == 2
    assert not (tmp_path / "out" / "test").exists()
    written = list(csv.DictReader(open(tmp_path / "out/train/metadata.csv", encoding="utf-8")))
    for r in written:
        assert (tmp_path / "out/train" / r["file_name"]).exists()
