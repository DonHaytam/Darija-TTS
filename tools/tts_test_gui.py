"""Local web UI to listen to the zero-shot MMS-Arabic model (models/mms-tts-ara), CPU only.

Run: python tools/tts_test_gui.py  -> open http://127.0.0.1:7860
Standard library server; no new dependencies. Audio is generated on demand, nothing is written to disk.
"""
import base64
import csv
import io
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Tokenizer, VitsModel, VitsTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "mms-tts-ara"
SENTENCES = ROOT / "reports" / "gui_sentences.csv"  # clean UTF-8 copy; eval_v4 sentences.csv has double-encoded Arabic
MAX_CHARS = 300
PORT = 7860
VOCAB_FILE = MODEL_DIR / "vocab.json"
# shortcut: None when models/ is not installed; synthesize() refuses then, so the module imports without model files
VOCAB = set(json.loads(VOCAB_FILE.read_text(encoding="utf-8"))) if VOCAB_FILE.exists() else None


def unsupported_chars(text):
    """Characters the model cannot pronounce (silently dropped by the tokenizer)."""
    return sorted({c for c in text if c not in VOCAB and c != " "})


PAGE = """<!doctype html><html lang="ar"><head><meta charset="utf-8">
<title>Darija TTS - zero-shot test</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0f1115;--card:#171a21;--line:#262b36;--text:#e8eaf0;--muted:#8a93a6;--accent:#6ee7b7;--warn:#fbbf24}
@media (prefers-color-scheme: light){:root{--bg:#f5f6fa;--card:#fff;--line:#e2e5ee;--text:#171a21;--muted:#5d6678;--accent:#0f9f6e;--warn:#b45309}}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--text)}
main{max-width:860px;margin:0 auto;padding:40px 20px}
h1{font-size:22px;margin:0 0 4px}p.sub{margin:0 0 28px;color:var(--muted)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px;margin-bottom:18px}
textarea{width:100%;min-height:110px;resize:vertical;background:transparent;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px;font:18px/1.7 system-ui,Segoe UI,sans-serif;direction:rtl}
textarea:focus{outline:2px solid var(--accent);border-color:transparent}
.row{display:flex;gap:12px;align-items:center;justify-content:space-between;margin-top:12px;flex-wrap:wrap}
.count{color:var(--muted);font-size:13px}
button{background:var(--accent);color:#06261b;border:0;border-radius:10px;padding:11px 22px;font-weight:650;cursor:pointer;font-size:15px}
button:disabled{opacity:.5;cursor:wait}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{background:transparent;color:var(--text);border:1px solid var(--line);font-weight:500;padding:7px 12px;font-size:14px;direction:rtl}
.chip:hover{border-color:var(--accent)}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
audio{width:100%;margin-top:6px}
.warn{color:var(--warn);font-size:14px;margin-top:10px;display:none}
.err{color:#ef4444;margin-top:10px;display:none}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:0 0 12px;font-weight:600}
</style></head><body><main>
<h1>Darija TTS &middot; zero-shot test</h1>
<p class="sub">Pick a model. MMS-Arabic is Modern Standard Arabic; Habibi MAR and DarijaTTS were trained on Darija.</p>

<section class="card">
<h2>Text</h2>
<textarea id="text" dir="rtl" placeholder="اكتب جملة بالدارجة..."></textarea>
<div class="row"><span class="count" id="count">0 / 300</span>
<div style="display:flex;gap:10px;align-items:center"><select id="model" style="background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:10px;max-width:420px"></select><button id="go">Generate</button></div></div>
<div class="warn" id="warn"></div><div class="err" id="err"></div>
</section>

<section class="card">
<h2>Result</h2>
<audio id="audio" controls></audio>
<div class="stats" style="margin-top:16px">
 <div class="stat"><b id="s-lat">-</b><span>Latency</span></div>
 <div class="stat"><b id="s-rtf">-</b><span>RTF</span></div>
 <div class="stat"><b id="s-dur">-</b><span>Audio</span></div>
 <div class="stat"><b id="s-len">-</b><span>Chars</span></div>
</div>
</section>

<section class="card">
<h2>Test sentences (test split, zero-shot run)</h2>
<div class="chips" id="chips"></div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const text = $('text'), go = $('go');
text.addEventListener('input', () => $('count').textContent = text.value.length + ' / 300');
async function synth(t) {
  const err = $('err'), warn = $('warn');
  err.style.display = warn.style.display = 'none';
  if (!t.trim()) { err.textContent = 'Enter some text.'; err.style.display = 'block'; return; }
  go.disabled = true; go.textContent = 'Generating...';
  try {
    const r = await fetch('/synthesize', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text: t, model: $('model').value})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || 'Request failed');
    $('audio').src = 'data:audio/wav;base64,' + j.wav;
    $('audio').play().catch(() => {});
    $('s-lat').textContent = j.latency_s.toFixed(2) + ' s';
    $('s-rtf').textContent = j.rtf.toFixed(2);
    $('s-dur').textContent = j.audio_s.toFixed(2) + ' s';
    $('s-len').textContent = j.chars;
    if (j.dropped.length) { warn.textContent = 'Not in the model vocabulary, silently skipped: ' + j.dropped.join(' '); warn.style.display = 'block'; }
  } catch (e) { err.textContent = e.message; err.style.display = 'block'; }
  finally { go.disabled = false; go.textContent = 'Generate'; }
}
go.addEventListener('click', () => synth(text.value));
text.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) synth(text.value); });
fetch('/models').then(r => r.json()).then(list => {
  list.forEach(m => {
    const o = new Option(m.label, m.id, false, m.id === 'mms-ara'); o.disabled = !m.available; $('model').add(o);
  });
});
fetch('/sentences').then(r => r.json()).then(list => {
  list.forEach(s => {
    const b = document.createElement('button'); b.className = 'chip'; b.textContent = s;
    b.onclick = () => { text.value = s; $('count').textContent = s.length + ' / 300'; synth(s); };
    $('chips').appendChild(b);
  });
});
</script></body></html>"""

# dir None = not runnable on this machine (disk or GPU); listed so the UI shows what is available.
MODELS = {
    "mms-ara": {"label": "MMS Arabic, zero-shot (local CPU)", "dir": MODEL_DIR},
    "darija-500m": {"label": "DarijaTTS 500M (trained on Darija; about 10x slower than MMS on CPU)", "dir": ROOT / "models" / "darija-500m" / "DarijaTTS-v0.1-500M"},
    "speecht5-voix1": {"label": "SpeechT5 fine-tuned (step 4001), voice 1: voix_1", "dir": ROOT / "models" / "speecht5-darija", "voice": "voix_1"},
    "speecht5-voix2": {"label": "SpeechT5 fine-tuned (step 4001), voice 2: voix_2", "dir": ROOT / "models" / "speecht5-darija", "voice": "voix_2"},
    "speecht5-voix3": {"label": "SpeechT5 fine-tuned (step 4001), voice 3: voix_3", "dir": ROOT / "models" / "speecht5-darija", "voice": "voix_3"},
    "model-a": {"label": "Model A, from scratch (VITS, Coqui, CPU): Arabic script input", "dir": ROOT / "models" / "model-a-vits-scratch"},
    "habibi-mar": {"label": "Habibi-TTS MAR (Moroccan Darija, zero-shot, CPU: about 40x slower than real time)", "dir": ROOT / "models" / "habibi-mar" / "Specialized" / "MAR"},
    "habibi-doda": {"label": "Habibi-TTS DODA (F5-TTS): 6 GB, needs a reference voice clip", "dir": None},
    "golha": {"label": "Golha Darija (Chatterbox LoRA): needs ~2 GB base model", "dir": None},
}
DARIJA_CODEC = ROOT / "models" / "darija-500m" / "wavtokenizer-large-75token-interface"
# Habibi needs torch < 2.9, so it runs from its own venv as a subprocess.
HABIBI_CLI = ROOT.parent / "envs" / "habibi" / "Scripts" / "habibi-tts_infer-cli.exe"
# Model A (Coqui TTS) runs from its own venv too, to keep this process free of the TTS package.
COQUI_PY = Path.home() / "envs" / "coqui" / "Scripts" / "python.exe"
HABIBI_REF = ROOT / "data" / "habibi_ref" / "anass_tts_darija-darija-000089.wav"  # local copy, not in git
HABIBI_REF_TEXT = "سير نبداو بالاخر كيلوت كيلوات لوترو تراك"
LOCK = threading.Lock()
_LOADED = {}
torch.set_num_threads(4)


def _synth_darija(text):
    try:
        import outetts  # only in the darijatts venv
    except ImportError:
        raise ValueError("DarijaTTS needs the darijatts environment: run this file with envs\\darijatts\\Scripts\\python.exe")
    with LOCK:
        if "darija-500m" not in _LOADED:
            base = MODELS["darija-500m"]["dir"]
            cfg = outetts.HFModelConfig_v2(model_path=str(base), tokenizer_path=str(base), device="cpu",
                                           wavtokenizer_model_path=str(DARIJA_CODEC), dtype=torch.bfloat16)  # bf16: float32 does not fit in RAM here
            _LOADED["darija-500m"] = outetts.InterfaceHF(model_version="0.3", cfg=cfg)
        t0 = time.perf_counter()
        out = _LOADED["darija-500m"].generate(config=outetts.GenerationConfig(
            text=text, temperature=0.3, repetition_penalty=1.1, max_length=4096))
        latency = time.perf_counter() - t0
    return out.audio.squeeze().float().cpu().numpy(), out.sr, latency


def _synth_habibi(text):
    if not HABIBI_CLI.exists():
        raise ValueError("Habibi needs the habibi environment: create envs\\habibi and pip install habibi-tts==0.1.3")
    d = MODELS["habibi-mar"]["dir"]
    # shortcut: the CLI reloads the 1.35 GB checkpoint on every request, so latency includes loading; keep a worker process if this is used often
    with LOCK, tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        p = subprocess.run([str(HABIBI_CLI), "--model", "Specialized", "--dialect", "MAR",
                            "--ckpt_file", str(d / "model_100000.safetensors"), "--vocab_file", str(d / "vocab.txt"),
                            "--ref_audio", str(HABIBI_REF), "--ref_text", HABIBI_REF_TEXT, "--gen_text", text,
                            "--device", "cpu", "--output_dir", tmp, "--output_file", "out.wav"],
                           capture_output=True, env={**os.environ, "PYTHONUTF8": "1"}, timeout=900)
        latency = time.perf_counter() - t0
        if p.returncode:  # usually out of memory on this PC; report it instead of crashing the server
            raise ValueError(f"Habibi failed (exit {p.returncode}): {p.stderr[-300:].decode('utf-8', 'replace')}")
        wav, sr = sf.read(os.path.join(tmp, "out.wav"))
    return wav, sr, latency


def _synth_model_a(text):
    if not COQUI_PY.exists():
        raise ValueError("Model A needs the Coqui environment: create ~\\envs\\coqui and install coqui-tts==0.27.3 and transformers==4.45.2")
    # shortcut: runs as a subprocess that reloads the 1 GB checkpoint on every request, so latency includes loading
    with LOCK, tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        p = subprocess.run([str(COQUI_PY), str(ROOT / "tools" / "model_a_synthesize.py"), str(MODELS["model-a"]["dir"]),
                            text, os.path.join(tmp, "out.wav")],
                           capture_output=True, env={**os.environ, "PYTHONUTF8": "1"}, timeout=900)
        latency = time.perf_counter() - t0
        if p.returncode:
            raise ValueError(f"Model A failed (exit {p.returncode}): {p.stderr[-300:].decode('utf-8', 'replace')}")
        wav, sr = sf.read(os.path.join(tmp, "out.wav"))
    return wav, sr, latency


_DIGIT_LETTERS = {"2": "a", "3": "aa", "5": "kh", "6": "tt", "7": "hh", "8": "gh", "9": "q"}  # normalisation.json digit_map


def speecht5_normalize(text):
    # shortcut: numbers are not spelled out as words (25 -> khamsa w aachrin); they stay as digits mapped to letters
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    t = "".join(_DIGIT_LETTERS.get(c, c) for c in t).replace("sh", "ch")
    t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)  # zwiiiine -> zwiine, as the model was trained
    return re.sub(r"([!?.,])\1+", r"\1", t)


def _synth_speecht5(text, voice):
    latin = speecht5_normalize(text)
    if not re.search(r"[a-z]", latin):
        raise ValueError("SpeechT5 Darija needs Latin-script Darija, for example: salam, kifach nta?")
    with LOCK:
        if "speecht5" not in _LOADED:  # one model in RAM, shared by the three voices
            d = MODELS["speecht5-voix1"]["dir"]
            _LOADED["speecht5"] = (SpeechT5Tokenizer.from_pretrained(str(d)),
                                          SpeechT5ForTextToSpeech.from_pretrained(str(d)).eval(),
                                          SpeechT5HifiGan.from_pretrained(str(d / "hifigan")).eval(),
                                          {k: torch.tensor(v).unsqueeze(0) for k, v in np.load(d / "voices.npz").items()})
        tok, model, voc, voices = _LOADED["speecht5"]
        inputs = tok(latin, return_tensors="pt")
        with torch.no_grad():
            t0 = time.perf_counter()
            wav = model.generate_speech(inputs["input_ids"], voices[voice], vocoder=voc)
            latency = time.perf_counter() - t0
    return wav.numpy(), 16000, latency


def synthesize(text, name="mms-ara"):
    if MODELS[name]["dir"] is None:
        raise ValueError(f"not installed on this machine: {MODELS[name]['label']}")
    if name == "darija-500m":
        wav, sr, latency = _synth_darija(text)
        return _result(wav, sr, latency, text, [])
    if name == "habibi-mar":
        wav, sr, latency = _synth_habibi(text)
        return _result(wav, sr, latency, text, [])
    if name == "model-a":
        wav, sr, latency = _synth_model_a(text)
        return _result(wav, sr, latency, text, [])
    if name.startswith("speecht5-"):
        try:
            wav, sr, latency = _synth_speecht5(text, MODELS[name]["voice"])
        except MemoryError:
            raise ValueError("not enough RAM for SpeechT5: close other applications and retry")
        return _result(wav, sr, latency, text, [])
    if VOCAB is None:
        raise ValueError("mms-ara not installed: models/mms-tts-ara/vocab.json missing")
    if not any(c in VOCAB for c in text):  # empty token lists crash the model, so reject here
        raise ValueError("none of the characters is in the model vocabulary")
    dropped = unsupported_chars(text)
    with LOCK:  # one model load and one inference at a time
        if name not in _LOADED:
            d = MODELS[name]["dir"]
            _LOADED[name] = (VitsTokenizer.from_pretrained(str(d)), VitsModel.from_pretrained(str(d)).eval())
        tok, model = _LOADED[name]
        inputs = tok(text, return_tensors="pt")
        with torch.no_grad():
            t0 = time.perf_counter()
            wav = model(**inputs).waveform[0].numpy()
            latency = time.perf_counter() - t0
    return _result(wav, model.config.sampling_rate, latency, text, dropped)


def _result(wav, sr, latency, text, dropped):
    audio_s = len(wav) / sr
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return {"wav": base64.b64encode(buf.getvalue()).decode(), "latency_s": latency,
            "audio_s": audio_s, "rtf": latency / audio_s if audio_s else 0.0,
            "chars": len(text), "dropped": dropped}


def sentences():
    with open(SENTENCES, encoding="utf-8", newline="") as f:
        return [r["text_model"] for r in csv.DictReader(f)]


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/models":
            self._send(200, json.dumps([{"id": k, "label": v["label"], "available": v["dir"] is not None}
                                        for k, v in MODELS.items()], ensure_ascii=False), "application/json")
        elif self.path == "/sentences":
            self._send(200, json.dumps(sentences(), ensure_ascii=False), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/synthesize":
            return self._send(404, "not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, name = body.get("text", "").strip(), body.get("model", "mms-ara")
        except (ValueError, TypeError, AttributeError):
            return self._send(400, json.dumps({"error": "bad request"}), "application/json")
        if name not in MODELS:
            return self._send(400, json.dumps({"error": f"unknown model {name}"}), "application/json")
        if not text or len(text) > MAX_CHARS:
            return self._send(400, json.dumps({"error": f"text must be 1 to {MAX_CHARS} characters"}, ensure_ascii=False), "application/json")
        try:
            result = synthesize(text, name)
        except ValueError as e:
            return self._send(400, json.dumps({"error": str(e)}), "application/json")
        self._send(200, json.dumps(result, ensure_ascii=False), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"open http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
