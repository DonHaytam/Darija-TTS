import csv
import math
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "qc" / "final_audio_qc.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

rows, cols = [], []
with (ROOT / "outputs/tts_v2/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
    r = csv.DictReader(f)
    rows = list(r)

bad = []
hashes = {}
for i, row in enumerate(rows, 1):
    p = ROOT / row["audio_path"]
    exists = p.is_file()
    result = {
        "sample_id": row["sample_id"],
        "source": row["source"],
        "exists": True if exists else False,
        "readable": False,
        "format_ok": False,
        "duration_ok": False,
        "sample_rate_ok": False,
        "channels_ok": False,
        "bits_ok": False,
        "nan_ok": False,
        "empty_ok": False,
        "duplicate_ok": True,
        "status": "",
        "issues": "",
    }
    if exists:
        try:
            info = sf.info(str(p))
            data, sr = sf.read(str(p), dtype="float64", always_2d=False)
            result["readable"] = True
            result["format_ok"] = info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
            result["sample_rate_ok"] = info.samplerate == 16000
            result["channels_ok"] = info.channels == 1
            result["bits_ok"] = info.subtype == "PCM_16"
            dur = info.frames / info.samplerate
            result["duration_ok"] = abs(dur - float(row["duration_seconds"])) < 0.05
            result["empty_ok"] = info.frames > 0 and float(data.std()) > 0.0
            result["nan_ok"] = bool(np.all(np.isfinite(data)))
            if not (result["format_ok"] and result["duration_ok"] and result["empty_ok"] and result["nan_ok"]):
                result["status"] = "audio_problem"
                result["issues"] = "format/duration/empty/nan"
            h = row.get("audio_sha256", "")
            if h in hashes and hashes[h] != row["sample_id"]:
                result["duplicate_ok"] = False
                result["status"] = "duplicate_audio"
                result["issues"] = "duplicate_sha256_with_" + hashes[h]
            hashes[h] = row["sample_id"]
        except Exception as exc:  # noqa: BLE001
            result["status"] = "unreadable"
            result["issues"] = str(exc).split(":")[0]
    else:
        result["status"] = "missing"
        result["issues"] = "missing"
    cols.append(result)
    if result["status"] != "":
        bad.append(result)

with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cols[0].keys()))
    w.writeheader()
    for c in cols:
        w.writerow(c)

from collections import Counter
print("qc rows", len(cols))
print("status counts", dict(Counter(c["status"] for c in cols if c["status"])))
print("qc output", OUT)
