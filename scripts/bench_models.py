"""Time and measure RAM of every runnable TTS model in tools/tts_test_gui.py, on the same sentences.

Uses the GUI's own synthesize() so the benchmark runs the same code path as the interface.
Arabic-script models get the same three Arabic sentences; SpeechT5 gets three Latin-script Darija sentences
because it cannot read Arabic script. Writes one CSV row per sentence.

Usage (run from tts_darija, in the env that has the model):
  python scripts/bench_models.py --models mms-ara model-a habibi-mar speecht5-voix1 --out paper/data/bench_main.csv
  envs\\darijatts\\Scripts\\python.exe scripts/bench_models.py --models darija-500m --out paper/data/bench_darijatts.csv
RAM = peak resident memory of this process plus its children (psutil), or the process peak working set if psutil is missing.
"""
import argparse
import csv
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import tts_test_gui as G  # noqa: E402

ARABIC = json.loads((ROOT / "reports/eval_v4/model_c_zero_shot/speed.json").read_text(encoding="utf-8"))["items"][:3]
ARABIC_TEXTS = [x["text"] for x in ARABIC]
LATIN_TEXTS = ["salam, kifach nta?", "wach nta mzyan lyoum?", "bghit nmchi ldar daba"]
IN_PROCESS = {"mms-ara", "darija-500m", "speecht5-voix1", "speecht5-voix2", "speecht5-voix3"}

try:
    import psutil
except ImportError:
    psutil = None


class _PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def own_peak_mb():
    k32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
    return pmc.PeakWorkingSetSize / 2**20


def tree_rss_mb():
    me = psutil.Process()
    procs = [me] + me.children(recursive=True)
    return sum(p.memory_info().rss for p in procs if p.is_running()) / 2**20


def run_measured(fn):
    """Call fn() and return (result, peak_ram_mb) with RAM sampled during the call."""
    peak = [0.0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], tree_rss_mb())
            except Exception:
                pass
            time.sleep(0.05)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    try:
        res = fn()
    finally:
        stop.set()
        th.join()
        peak[0] = max(peak[0], tree_rss_mb()) if psutil else own_peak_mb()
    return res, peak[0]


def bench(name, texts, writer):
    if name in IN_PROCESS:  # first call loads the model into RAM; warm up once, not recorded
        G.synthesize(texts[0], name)
    for i, text in enumerate(texts):
        row = {"model": name, "idx": i, "text": text, "status": "ok", "audio_s": "", "latency_s": "", "rtf": "",
               "peak_ram_mb": "", "wall_s": "", "error": ""}
        t0 = time.perf_counter()
        try:
            res, peak_mb = run_measured(lambda: G.synthesize(text, name))
            row.update(audio_s=round(res["audio_s"], 3), latency_s=round(res["latency_s"], 3), rtf=round(res["rtf"], 3),
                       peak_ram_mb=round(peak_mb, 1))
        except Exception as e:  # a failed generation is a result: count it, do not stop the run
            row.update(status="error", error=f"{type(e).__name__}: {e}"[:200])
        row["wall_s"] = round(time.perf_counter() - t0, 3)
        writer.writerow(row)
        print(row["model"], i, row["status"], row["rtf"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fields = ["model", "idx", "text", "status", "audio_s", "latency_s", "rtf", "peak_ram_mb", "wall_s", "error"]
    with open(ROOT / a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name in a.models:
            texts = LATIN_TEXTS if name.startswith("speecht5") else ARABIC_TEXTS
            bench(name, texts, w)


if __name__ == "__main__":
    main()
