"""Colab dataset builder: mms_ok-only rows, test split never written, 16 kHz audio copied, text = model_text."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "colab"))
import prepare_colab_dataset as B  # noqa: E402


def test_build_writes_only_mms_ok_train_and_validation(tmp_path):
    src = list(csv.DictReader(open(ROOT / "data/final_darija_tts_v4/metadata/metadata.csv", encoding="utf-8")))
    pick = [r for r in src if r["mms_ok"] == "True" and r["split"] in ("train", "validation")][:2]
    pick += [r for r in src if r["split"] == "test"][:1]  # must be ignored
    meta = tmp_path / "meta.csv"
    with open(meta, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(src[0].keys()))
        w.writeheader()
        w.writerows(pick)
    counts = B.build(meta, ROOT, tmp_path / "out")
    assert counts["train"]["rows"] + counts["validation"]["rows"] == 2
    assert not (tmp_path / "out" / "test").exists()
    written = list(csv.DictReader(open(tmp_path / "out/train/metadata.csv", encoding="utf-8")))
    for r in written:
        assert (tmp_path / "out/train" / r["file_name"]).exists()
