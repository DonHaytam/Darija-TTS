"""Build the audiofolder that the MMS fine-tuning script reads: train/ and validation/ with metadata.csv.

Keeps only rows with mms_ok=True and the train/validation splits (test is never written here).
Text is model_text (the string the MMS tokenizer sees). Audio is copied from --audio_root into --out (local disk),
so training does not read every file from Google Drive. Usage:
  python prepare_colab_dataset.py --metadata final_darija_tts_v4/metadata/metadata.csv --audio_root <dir with data/> --out /content/mms_data
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import soundfile as sf

SPLITS = ("train", "validation")


def build(metadata, audio_root, out):
    out = Path(out)
    counts = {}
    rows = [r for r in csv.DictReader(open(metadata, encoding="utf-8", newline="")) if r["mms_ok"] == "True"]
    for sp in SPLITS:
        part = [r for r in rows if r["split"] == sp]
        (out / sp / "audio").mkdir(parents=True, exist_ok=True)
        seconds = 0.0
        with open(out / sp / "metadata.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "text"])
            for r in part:
                src = Path(audio_root) / r["audio_path"]
                info = sf.info(src)
                assert info.samplerate == 16000 and info.channels == 1, f"{src}: expected 16 kHz mono"
                name = f"{r['recording_id']}.wav"
                shutil.copyfile(src, out / sp / "audio" / name)
                w.writerow([f"audio/{name}", r["model_text"]])
                seconds += info.duration
        counts[sp] = {"rows": len(part), "hours": round(seconds / 3600, 3)}
    (out / "dataset_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--audio_root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(json.dumps(build(a.metadata, a.audio_root, a.out), indent=2))
