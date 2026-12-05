"""Synthesise test sentences with a VITS-style TTS model and measure latency, real-time factor and memory.

Sentences: the v4 test split, rows with mms_ok=True (every character is in the MMS Arabic vocabulary), seeded.
Writes WAVs and reports/eval_v4/<name>/speed.json. CER/WER and audio quality are NOT measured here.
Usage: python scripts/eval_tts_speed.py --model models/mms-tts-ara --name zero_shot_mms --n 10
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import VitsModel, VitsTokenizer

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rows = [r for r in csv.DictReader(open(ROOT / "data/final_darija_tts_v4/metadata/test.csv", encoding="utf-8"))
            if r["mms_ok"] == "True"]
    sents = random.Random(args.seed).sample(rows, args.n)
    tok = VitsTokenizer.from_pretrained(str(ROOT / args.model))
    model = VitsModel.from_pretrained(str(ROOT / args.model)).eval()
    torch.set_num_threads(4)
    out = ROOT / "reports" / "eval_v4" / args.name
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with torch.no_grad():
        for i, r in enumerate(sents):
            inputs = tok(r["model_text"], return_tensors="pt")
            t0 = time.perf_counter()
            wav = model(**inputs).waveform[0].numpy()
            dt = time.perf_counter() - t0
            sr = model.config.sampling_rate
            dur = len(wav) / sr
            sf.write(out / f"{i:02d}.wav", wav, sr, subtype="PCM_16")
            results.append({"recording_id": r["recording_id"], "text": r["model_text"], "audio_s": round(dur, 3),
                            "latency_s": round(dt, 3), "rtf": round(dt / dur, 3) if dur else None})
    rtf = [x["rtf"] for x in results if x["rtf"] is not None]
    summary = {"model": args.model, "device": "cpu", "threads": 4, "n": len(results), "seed": args.seed,
               "sampling_rate": model.config.sampling_rate, "rtf_median": round(sorted(rtf)[len(rtf) // 2], 3),
               "rtf_mean": round(sum(rtf) / len(rtf), 3), "latency_median_s": sorted(x["latency_s"] for x in results)[len(results) // 2],
               "items": results}
    (out / "speed.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("n", "rtf_median", "rtf_mean", "latency_median_s")}, indent=2))


if __name__ == "__main__":
    main()
