"""Regenerate paper figures and the aggregated data table from project artifacts (read-only inputs).

Inputs : paper/data/bench_main.csv, paper/data/bench_darijatts.csv (scripts/bench_models.py),
         final metadata.csv (corpus durations, passed as --metadata).
Outputs: paper/figures/*.pdf, paper/data/aggregate_models.csv
Usage  : python paper/make_figures.py --metadata <final_darija_tts/metadata/metadata.csv>
"""
import argparse
import csv
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "paper" / "data"
OUT = ROOT / "paper" / "figures"
LABELS = {"mms-ara": "MMS-ara (zero-shot)", "darija-500m": "DarijaTTS 500M", "speecht5-voix1": "SpeechT5 voix 1",
          "speecht5-voix2": "SpeechT5 voix 2", "speecht5-voix3": "SpeechT5 voix 3", "model-a": "Modèle A (VITS scratch)",
          "habibi-mar": "Habibi-TTS MAR"}


def load_bench():
    rows = []
    for name in ("bench_main.csv", "bench_darijatts.csv"):
        p = DATA / name
        if p.exists():
            rows += list(csv.DictReader(open(p, encoding="utf-8", newline="")))
    return rows


def aggregate(rows):
    out = []
    for key, label in LABELS.items():
        rs = [r for r in rows if r["model"] == key]
        if not rs:
            continue
        ok = [r for r in rs if r["status"] == "ok"]
        f = lambda k: [float(r[k]) for r in ok if r[k] != ""]
        ram = f("peak_ram_mb")
        out.append({"model": key, "label": label, "n_total": len(rs), "n_ok": len(ok), "n_error": len(rs) - len(ok),
                    "audio_s_total": round(sum(f("audio_s")), 3),
                    "rtf_median": round(st.median(f("rtf")), 3) if ok else "",
                    "latency_median_s": round(st.median(f("latency_s")), 3) if ok else "",
                    "peak_ram_mb_max": round(max(ram), 1) if ram else ""})
    return out


def bar(agg, field, ylabel, fname):
    ok = [a for a in agg if a[field] != ""]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    vals = [float(a[field]) for a in ok]
    ax.barh([a["label"] for a in ok], vals, color="#4477aa")
    ax.set_xlim(0, max(vals) * 1.2)  # explicit limit so the largest bar (Habibi) is never clipped
    assert max(vals) <= ax.get_xlim()[1]
    ax.set_xlabel(ylabel)
    ax.tick_params(axis="y", labelsize=6)
    ax.tick_params(axis="x", labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)


def duration_hist(metadata):
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(metadata, encoding="utf-8-sig", newline="")))
    groups = {"dvoice_darija_v1_1": "DVOICE", "tachelhiyt_darija": "Tachelhiyt-Darija (côté darija)"}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for key, label in groups.items():
        d = [float(r["duration"]) for r in rows if r["source_dataset"] == key]
        ax.hist(d, bins=30, alpha=0.6, label=f"{label} (n={len(d)})")
    ax.set_xlabel("Durée du clip (s)")
    ax.set_ylabel("Clips")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "duration_hist.pdf")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    agg = aggregate(load_bench())
    with open(DATA / "aggregate_models.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)
    bar(agg, "rtf_median", "RTF médian (CPU, 4 threads)", "rtf_models.pdf")
    bar(agg, "latency_median_s", "Latence médiane (s)", "latency_models.pdf")
    bar(agg, "peak_ram_mb_max", "RAM pic maximale (Mo)", "ram_models.pdf")
    duration_hist(a.metadata)
    print("aggregated", len(agg), "models; figures written to", OUT)
