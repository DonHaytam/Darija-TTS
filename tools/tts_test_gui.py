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
VOCAB = set(json.loads((MODEL_DIR / "vocab.json").read_text(encoding="utf-8")))


def unsupported_chars(text):
    """Characters the model cannot pronounce (silently dropped by the tokenizer)."""
    return sorted({c for c in text if c not in VOCAB and c != " "})


PAGE = """<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Darija TTS — Synthèse vocale</title>
<style>
:root{
  --ink:#2a1019; --muted:#6f5d66; --burgundy:#7a1c3b;
  --rose:#e8456b; --rose-d:#cf2a55; --rose-50:#fff7f9; --rose-100:#ffe9ef; --rose-200:#fbd0da; --line:#f3c9d3;
  --field:#fff7f9; --danger:#b42318; --shadow:0 26px 60px -28px rgba(207,42,85,.32);
}
*{box-sizing:border-box}
html{color-scheme:light;background:#fff}
body{margin:0;min-height:100vh;color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;-webkit-font-smoothing:antialiased;
  background:
    radial-gradient(760px 380px at 6% 30%,rgba(255,176,198,.5),transparent 70%),
    radial-gradient(640px 420px at 96% 8%,rgba(255,205,217,.55),transparent 70%),
    linear-gradient(180deg,#fff 0%,#fff8fa 55%,#fff 100%);overflow-x:hidden}
body::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background-image:linear-gradient(rgba(240,160,184,.22) 1px,transparent 1px),linear-gradient(90deg,rgba(240,160,184,.22) 1px,transparent 1px);
  background-size:46px 46px;
  -webkit-mask-image:linear-gradient(180deg,#000 0%,transparent 62%);mask-image:linear-gradient(180deg,#000 0%,transparent 62%)}

/* en-tête */
header{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.82);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  border-bottom:1px solid var(--rose-100);box-shadow:0 8px 30px -22px rgba(207,42,85,.35)}
.nav{max-width:1120px;margin:auto;padding:13px 28px;display:flex;align-items:center;justify-content:space-between;gap:16px}
.brand{display:flex;align-items:center;gap:11px;font-size:20px;font-weight:800;letter-spacing:-.03em}
.brand b{color:var(--rose)}
.logo{width:38px;height:38px;border-radius:12px;display:grid;place-items:center;color:#fff;
  background:linear-gradient(135deg,var(--rose),var(--rose-d));box-shadow:0 8px 20px -6px rgba(207,42,85,.55)}

main{position:relative;z-index:1;max-width:1120px;margin:0 auto;padding:0 28px}

/* hero */
.hero{display:grid;grid-template-columns:1.1fr .9fr;gap:30px;align-items:center;padding:70px 0 54px}
.eyebrow{display:inline-block;font-size:12px;letter-spacing:.2em;font-weight:800;color:var(--rose-d);background:var(--rose-100);border:1px solid var(--rose-200);padding:7px 14px;border-radius:999px}
h1{font-size:clamp(38px,6vw,64px);line-height:1.03;letter-spacing:-.045em;margin:20px 0 16px;font-weight:800;text-wrap:balance}
h1 span{display:block;color:var(--burgundy)}
.lead{max-width:50ch;font-size:1.12rem;color:var(--muted);margin:0}

.art{position:relative;height:290px;perspective:1100px}
.sheet{position:absolute;inset:14px 34px 30px 14px;background:#fff;border:1px solid var(--line);border-radius:24px;padding:28px;overflow:hidden;
  box-shadow:var(--shadow),inset 0 1px 0 #fff;transform:rotateY(-14deg) rotateX(5deg) rotateZ(-1.5deg);animation:float 7s ease-in-out infinite}
@keyframes float{50%{transform:rotateY(-14deg) rotateX(5deg) rotateZ(-1.5deg) translateY(-9px)}}
.ln{display:block;height:9px;border-radius:9px;margin:0 0 17px;width:var(--w);margin-left:var(--x,0);background:var(--c,#e3a9b8)}
.band{position:absolute;left:0;right:0;top:50%;height:84px;background:linear-gradient(180deg,transparent,rgba(255,128,156,.3) 50%,transparent)}
.band::after{content:"";position:absolute;left:0;right:0;top:50%;height:2px;background:linear-gradient(90deg,transparent,var(--rose) 18%,var(--rose) 82%,transparent)}
.mini{position:absolute;left:28px;right:28px;top:50%;transform:translateY(-50%);display:flex;align-items:center;justify-content:center;gap:4px;height:44px}
.mini i{flex:1;max-width:6px;border-radius:5px;height:var(--h);background:linear-gradient(180deg,var(--rose),var(--rose-d));animation:eq 1.1s ease-in-out infinite alternate;animation-delay:var(--d)}
@keyframes eq{from{transform:scaleY(1)}to{transform:scaleY(.35)}}
.orb{position:absolute;right:8px;bottom:6px;width:72px;height:72px;border-radius:50%;display:grid;place-items:center;color:#fff;
  background:radial-gradient(circle at 30% 25%,#f98aa5,var(--rose-d));
  box-shadow:0 0 0 10px rgba(232,69,107,.13),0 0 0 22px rgba(232,69,107,.07),0 18px 36px -10px rgba(207,42,85,.65)}

/* cartes */
.card{background:#fff;border:1px solid var(--line);border-radius:26px;padding:34px clamp(22px,4vw,42px);box-shadow:var(--shadow)}
.stack{max-width:780px;margin:0 auto;display:grid;gap:26px;padding-bottom:20px}
.card h2{font-size:21px;letter-spacing:-.02em;margin:0 0 8px;text-align:center}
.card .hint{font-size:14.5px;color:var(--muted);margin:0;text-align:center}
.card hr{border:0;border-top:1px solid var(--rose-100);margin:22px 0 24px}
label{display:block;font-size:13px;font-weight:700;margin-bottom:9px}

textarea{display:block;width:100%;min-height:190px;resize:vertical;padding:16px 18px;border:1px solid var(--rose-200);border-radius:14px;background:var(--field);
  color:var(--ink);font:inherit;font-size:1.05rem;line-height:1.75;transition:border-color .2s,box-shadow .2s,background .2s}
textarea:focus{outline:none;border-color:var(--rose);background:#fff;box-shadow:0 0 0 4px rgba(232,69,107,.14)}
.meter{height:3px;border-radius:3px;background:var(--rose-100);margin:13px 1px 0;overflow:hidden}
.meter i{display:block;height:100%;width:0;border-radius:3px;background:linear-gradient(90deg,#f98aa5,var(--rose-d));transition:width .25s}
.meta{display:flex;justify-content:space-between;align-items:center;margin:9px 0 22px;color:var(--muted);font-size:12.5px}
.clear{font:inherit;border:0;background:none;color:var(--muted);cursor:pointer;padding:4px 8px;margin-left:-8px;border-radius:8px}
.clear:hover{color:var(--rose-d);background:var(--rose-100)}

.actions{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
select{background:#fff;color:var(--ink);border:1px solid var(--rose-200);border-radius:12px;padding:11px 12px;max-width:420px;font:inherit;font-size:14px}
select:focus{outline:none;border-color:var(--rose)}
.primary{display:inline-flex;align-items:center;justify-content:center;gap:10px;font:inherit;font-weight:750;font-size:1rem;color:#fff;cursor:pointer;border:0;
  padding:14px 28px;border-radius:12px;background:linear-gradient(180deg,var(--rose),var(--rose-d));
  box-shadow:0 14px 28px -12px rgba(207,42,85,.75),inset 0 1px 0 rgba(255,255,255,.3);transition:transform .18s,box-shadow .2s,filter .2s}
.primary:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 20px 34px -12px rgba(207,42,85,.8),inset 0 1px 0 rgba(255,255,255,.35)}
.primary:active:not(:disabled){transform:none}
.primary:disabled{opacity:.5;cursor:not-allowed;box-shadow:none}
.primary.busy{opacity:1;cursor:progress}
.primary .spin{display:none;width:17px;height:17px;border-radius:50%;border:2.5px solid rgba(255,255,255,.4);border-top-color:#fff;animation:rot .8s linear infinite}
.primary.busy .spin{display:block}.primary.busy .ico{display:none}
@keyframes rot{to{transform:rotate(360deg)}}
button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid rgba(232,69,107,.45);outline-offset:3px}
#msg{margin:0;font-size:14px;color:var(--muted);min-height:22px;flex:1;min-width:200px}
.err{color:var(--danger);font-weight:650}
.warn{color:#b45309;font-size:14px;margin-top:12px;display:none}

.chips{display:flex;flex-wrap:wrap;gap:8px;justify-content:center}
.chip{font:inherit;background:var(--rose-50);color:var(--burgundy);border:1px solid var(--rose-200);font-weight:600;padding:7px 13px;font-size:14px;border-radius:999px;cursor:pointer;direction:rtl}
.chip:hover{border-color:var(--rose);background:var(--rose-100)}

/* résultat */
.out-head{display:flex;flex-direction:column;align-items:center;gap:10px}
.badge{font-size:11px;font-weight:800;letter-spacing:.08em;white-space:nowrap;color:var(--burgundy);background:var(--rose-100);border:1px solid var(--rose-200);padding:5px 12px;border-radius:999px}
.wave{display:flex;align-items:center;justify-content:center;gap:4px;height:92px;margin:20px 0 18px;padding:0 16px;border-radius:16px;
  background:linear-gradient(180deg,var(--rose-50),#fff);border:1px solid var(--rose-100)}
.wave i{flex:1;max-width:7px;border-radius:6px;height:var(--h);opacity:.4;background:linear-gradient(180deg,#f98aa5,var(--rose-d))}
.busy .wave i,.playing .wave i{opacity:1;animation:bounce .75s ease-in-out infinite alternate;animation-delay:var(--d)}
@keyframes bounce{from{transform:scaleY(1)}to{transform:scaleY(.28)}}
audio{display:block;width:100%;height:48px;border-radius:999px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:18px}
.stat{background:var(--rose-50);border:1px solid var(--rose-100);border-radius:14px;padding:12px 14px;text-align:center}
.stat b{display:block;font-size:20px;font-variant-numeric:tabular-nums;color:var(--burgundy)}
.stat span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.06em}
a.download{display:flex;align-items:center;justify-content:center;gap:9px;text-decoration:none;color:var(--burgundy);font-weight:700;
  border:1px solid var(--rose-200);background:var(--rose-50);padding:13px;margin-top:14px;border-radius:12px;transition:background .2s,border-color .2s,transform .2s}
a.download:hover{background:var(--rose-100);border-color:var(--rose);transform:translateY(-1px)}
[hidden]{display:none!important}
footer{position:relative;z-index:1;text-align:center;color:var(--muted);font-size:12.5px;margin:34px 0 36px}

@media(max-width:860px){.hero{grid-template-columns:1fr;padding:46px 0 36px}.art{display:none}}
@media(max-width:560px){main{padding:0 14px}.nav{padding:12px 16px}.card{padding:26px 18px;border-radius:22px}.primary{width:100%}.actions{gap:10px}.stats{grid-template-columns:repeat(2,1fr)}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
</head>
<body>

<header><div class="nav">
  <div class="brand"><span class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" aria-hidden="true"><path d="M3 10v4M7 6v12M12 3v18M17 6v12M21 10v4"/></svg></span><span>Darija TTS<b>.</b></span></div>
</div></header>

<main>
  <section class="hero">
    <div>
      <span class="eyebrow">SYNTHÈSE VOCALE MAROCAINE</span>
      <h1>Donnez une voix<span>à vos mots.</span></h1>
      <p class="lead">Transformez votre texte en darija marocaine en un fichier audio.</p>
    </div>
    <div class="art" aria-hidden="true">
      <div class="sheet">
        <i class="ln" style="--w:44%;--c:#c0506f"></i>
        <i class="ln" style="--w:72%;--x:8%"></i>
        <i class="ln" style="--w:40%;--x:16%;--c:#efd0d8"></i>
        <div class="band"></div>
        <div class="mini" id="mini"></div>
        <i class="ln" style="--w:34%;--x:12%;--c:#efd0d8;margin-top:84px"></i>
        <i class="ln" style="--w:62%;--x:4%;--c:#c0506f"></i>
        <i class="ln" style="--w:30%;--c:#efd0d8"></i>
      </div>
      <div class="orb"><svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 5L6 9H3v6h3l5 4V5z"/><path d="M15.5 8.5a5 5 0 010 7M18.5 5.5a9 9 0 010 13"/></svg></div>
    </div>
  </section>

  <div class="stack">
    <section class="card">
      <h2>Votre texte</h2>
      <p class="hint">Choisissez un modèle, puis écrivez votre texte (300 caractères maximum).</p>
      <hr>
      <label for="text">Texte à prononcer</label>
      <textarea id="text" dir="auto" maxlength="300" placeholder="اكتب جملة بالدارجة... ou écrivez en lettres latines"></textarea>
      <div class="meter" aria-hidden="true"><i id="fill"></i></div>
      <div class="meta"><span id="count">0 / 300</span><button class="clear" id="clear" type="button">Effacer</button></div>
      <div class="actions">
        <div class="controls"><label for="model" style="margin:0">Modèle</label><select id="model"></select></div>
        <button class="primary" id="go" type="button">
          <svg class="ico" width="17" height="17" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>
          <span class="spin" aria-hidden="true"></span>
          <span id="goLabel">Générer l’audio</span>
        </button>
        <p id="msg" role="status" aria-live="polite"></p>
      </div>
      <div class="warn" id="warn"></div>
    </section>

    <section class="card" id="output">
      <div class="out-head"><h2 style="margin:0">Audio généré</h2><span class="badge">WAV</span></div>
      <p class="hint" id="audioHint" style="margin-top:10px">Votre audio apparaîtra ici après la génération.</p>
      <div class="wave" id="wave" aria-hidden="true"></div>
      <audio id="player" controls hidden></audio>
      <a id="download" class="download" download="darija.wav" hidden>
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12m0 0l-4-4m4 4l4-4M4 20h16"/></svg>
        Télécharger le fichier WAV
      </a>
      <div class="stats">
        <div class="stat"><b id="s-lat">-</b><span>Latence</span></div>
        <div class="stat"><b id="s-rtf">-</b><span>RTF</span></div>
        <div class="stat"><b id="s-dur">-</b><span>Durée audio</span></div>
        <div class="stat"><b id="s-len">-</b><span>Caractères</span></div>
      </div>
    </section>

    <section class="card">
      <h2>Phrases de test</h2>
      <p class="hint" style="margin-bottom:16px">Phrases du jeu de test, pour écouter rapidement un modèle.</p>
      <div class="chips" id="chips"></div>
    </section>
  </div>
</main>

<footer>Darija TTS · Projet de synthèse vocale</footer>

<script>
const $ = id => document.getElementById(id);
const text = $("text"), go = $("go"), msg = $("msg"), player = $("player"), download = $("download"), output = $("output"), warn = $("warn");
let busy = false, url = null;

/* ondes décoratives : grande (résultat) et petite (illustration) */
function bars(container, n, min, span, step) {
  for (let i = 0; i < n; i++) {
    const v = 0.22 + 0.78 * Math.abs(Math.sin(i * 0.55) * Math.cos(i * 0.21)) + 0.08 * Math.sin(i * 1.9);
    const b = document.createElement("i");
    b.style.setProperty("--h", Math.round(min + span * Math.min(1, v)) + "px");
    b.style.setProperty("--d", ((i % 12) * step).toFixed(2) + "s");
    container.appendChild(b);
  }
}
bars($("wave"), 46, 10, 62, 0.06);
bars($("mini"), 22, 8, 30, 0.07);

function update() {
  $("fill").style.width = Math.min(100, text.value.length / 300 * 100) + "%";
  $("count").textContent = text.value.length + " / 300";
  go.disabled = busy || !text.value.trim();
  go.classList.toggle("busy", busy);
}
text.addEventListener("input", update);
text.addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") go.click(); });
$("clear").onclick = () => { text.value = ""; update(); text.focus(); };
update();

player.addEventListener("play", () => output.classList.add("playing"));
player.addEventListener("pause", () => output.classList.remove("playing"));
player.addEventListener("ended", () => output.classList.remove("playing"));

async function synth(t) {
  if (busy || !t.trim()) return;
  busy = true; update();
  msg.className = ""; msg.textContent = "Synthèse en cours, veuillez patienter...";
  warn.style.display = "none";
  $("goLabel").textContent = "Génération en cours...";
  output.classList.add("busy"); player.pause(); player.hidden = true; download.hidden = true;
  $("audioHint").textContent = "Génération de votre audio...";
  try {
    const r = await fetch("/synthesize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: t, model: $("model").value })
    });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || "Erreur du serveur.");
    const bytes = Uint8Array.from(atob(j.wav), c => c.charCodeAt(0));
    if (url) URL.revokeObjectURL(url);
    url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    player.src = url; download.href = url;
    player.hidden = false; download.hidden = false;
    $("s-lat").textContent = j.latency_s.toFixed(2) + " s";
    $("s-rtf").textContent = j.rtf.toFixed(2);
    $("s-dur").textContent = j.audio_s.toFixed(2) + " s";
    $("s-len").textContent = j.chars;
    if (j.dropped.length) { warn.textContent = "Caractères absents du vocabulaire du modèle, ignorés : " + j.dropped.join(" "); warn.style.display = "block"; }
    $("audioHint").textContent = "Votre audio est prêt à être écouté.";
    msg.textContent = "Audio généré avec succès.";
    player.play().catch(() => {});
  } catch (e) {
    msg.className = "err"; msg.textContent = e.message;
    $("audioHint").textContent = "La génération a échoué. Réessayez.";
  } finally {
    busy = false; output.classList.remove("busy");
    $("goLabel").textContent = "Générer l’audio"; update();
  }
}
go.onclick = () => synth(text.value);

fetch("/models").then(r => r.json()).then(list => {
  list.forEach(m => {
    const o = new Option(m.label, m.id, false, m.id === "mms-ara"); o.disabled = !m.available; $("model").add(o);
  });
});
fetch("/sentences").then(r => r.json()).then(list => {
  list.forEach(s => {
    const b = document.createElement("button"); b.className = "chip"; b.textContent = s;
    b.onclick = () => { text.value = s; update(); synth(s); };
    $("chips").appendChild(b);
  });
});
</script>
</body>
</html>"""

# dir None = not runnable on this machine (disk or GPU); listed so the UI shows what is available.
MODELS = {
    "mms-ara": {"label": "MMS Arabic, zero-shot (local CPU)", "dir": MODEL_DIR},
    "darija-500m": {"label": "DarijaTTS 500M (trained on Darija; about 10x slower than MMS on CPU)", "dir": ROOT / "models" / "darija-500m" / "DarijaTTS-v0.1-500M"},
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
