"""Darija TTS - application web Flask (inference seule).

Structure attendue :
    model/
      final/        <- dossier "final" du Drive (ou un checkpoint-XXXX renomme en final)
      voices.npz    <- fichier voices.npz du meme run
"""
import io, json, math, os, re, hashlib, threading, unicodedata
import numpy as np
import soundfile as sf
import torch
from flask import Flask, jsonify, render_template, request, send_file
try:
    import noisereduce as nr
except ImportError:
    nr = None
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan

MODEL_DIR   = os.environ.get("MODEL_DIR", "model/final")
VOICES_PATH = os.environ.get("VOICES_PATH", "model/voices.npz")
MAX_CHARS   = int(os.environ.get("MAX_CHARS", 2000))
TRIES       = int(os.environ.get("TRIES", 4))          # essais max par morceau (2 si CPU lent)
DENOISE     = os.environ.get("DENOISE", "1") == "1"     # "0" si la voix parait etouffee
CHUNK_CHARS = int(os.environ.get("CHUNK_CHARS", 100))
VOCODER_DIR = os.environ.get("VOCODER_DIR", "model/vocoder")   # vocodeur affine (notebook v3), sinon celui de Microsoft
PAUSE_COMMA, PAUSE_SENT, PAUSE_PARA = 0.18, 0.35, 0.7
SR, HOP     = 16000, 256

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Appareil :", device)

# ---------- Chargement ----------
processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
tokenizer = processor.tokenizer
ALLOWED = {c for c in "abcdefghijklmnopqrstuvwxyz',.?!"
           if tokenizer.convert_tokens_to_ids(c) != tokenizer.unk_token_id}

# ---------- Normalisation (IDENTIQUE a l'entrainement, ne pas modifier) ----------
DIGIT_MAP = {"2": "a", "3": "aa", "5": "kh", "6": "tt", "7": "hh", "8": "gh", "9": "q"}
_UNITS = ["sifr","wahd","jouj","tlata","rb3a","khamsa","stta","sb3a","tmnya","ts3oud"]
_TEENS = {10:"3chra",11:"hdach",12:"tnach",13:"tlatach",14:"rb3tach",15:"khamstach",
          16:"sttach",17:"sb3tach",18:"tmntach",19:"ts3tach"}
_TENS  = {20:"3chrin",30:"tlatin",40:"rb3in",50:"khamsin",60:"sttin",70:"sb3in",80:"tmanin",90:"ts3in"}
_HUND  = {1:"mya",2:"miyatin",3:"tlatmya",4:"rb3mya",5:"khamsmya",6:"sttmya",7:"sb3mya",8:"tmnmya",9:"ts3mya"}

def number_to_darija(n):
    if n < 10: return _UNITS[n]
    if n < 20: return _TEENS[n]
    if n < 100:
        t, u = n - n % 10, n % 10
        return _TENS[t] if u == 0 else f"{_UNITS[u]} w {_TENS[t]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return _HUND[h] if r == 0 else f"{_HUND[h]} w {number_to_darija(r)}"
    if n < 100000:
        k, r = divmod(n, 1000)
        if k == 1: head = "alf"
        elif k == 2: head = "alfin"
        elif k <= 10: head = f"{_UNITS[k]} alaf"
        else: head = f"{number_to_darija(k)} alf"
        return head if r == 0 else f"{head} w {number_to_darija(r)}"
    return " ".join(_UNITS[int(c)] for c in str(n))

def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")

def base_normalize(t):
    t = strip_accents(str(t).lower().strip())
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = re.sub(r"[^a-z0-9' ,.?!]", " ", t)
    t = t.replace("sh", "ch")
    t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)
    t = re.sub(r"([,.?!])\1+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()

def _apply_digits(w):
    return "".join(DIGIT_MAP.get(c, c) for c in w)

def make_normalizer(allowed=None):
    def normalize_text(t):
        t = base_normalize(t)
        def conv(m):
            w = m.group(0)
            if w.isdigit():
                return _apply_digits(number_to_darija(int(w)) if len(w) <= 5 else
                                     " ".join(_UNITS[int(c)] for c in w))
            return _apply_digits(w)
        t = re.sub(r"[a-z0-9']+", conv, t)
        t = re.sub(r"([a-z])\1{2,}", r"\1\1", t)
        if allowed is not None:
            t = "".join(c for c in t if c == " " or c in allowed)
        return re.sub(r"\s+", " ", t).strip()
    return normalize_text

normalize_text = make_normalizer(ALLOWED)

# Verification de l'empreinte (comme dans le notebook de test)
PROBES = ["salam, kifach nta? labas 3lik?", "5oya 9ra 7na 8ir 6ab 2ana", "3ndi 25 dh w 2026",
          "Café ÉTÉ zwiiiine!!", "sh ch kh gh"]
NORM_FP = hashlib.md5("|".join(normalize_text(p) for p in PROBES).encode()).hexdigest()[:8]
fp_file = os.path.join(MODEL_DIR, "norm_fingerprint.txt")
if os.path.exists(fp_file):
    saved = open(fp_file).read().strip()
    if saved != NORM_FP:
        raise RuntimeError(f"Normalisation differente de l'entrainement ({saved} != {NORM_FP})")
    print("Empreinte OK :", NORM_FP)

tts_model = SpeechT5ForTextToSpeech.from_pretrained(MODEL_DIR).to(device).eval()
VOC_SRC = VOCODER_DIR if os.path.isdir(VOCODER_DIR) else "microsoft/speecht5_hifigan"
print("Vocodeur :", VOC_SRC)
vocoder = SpeechT5HifiGan.from_pretrained(VOC_SRC).to(device).eval()
voice_embs = {k: v for k, v in np.load(VOICES_PATH).items()}
FIXED_VOICE = "voix_6"
if FIXED_VOICE not in voice_embs:
    raise RuntimeError(f"Voix 6 introuvable. Voix disponibles : {list(voice_embs)}")
print("Voix active :", FIXED_VOICE)

# Duree normale par token (fichier produit par le notebook v2, dans le dossier final)
STATS_PATH = os.path.join(MODEL_DIR, "tts_stats.json")
tts_stats = json.load(open(STATS_PATH)) if os.path.exists(STATS_PATH) else None
print("Stats de duree :", "OK" if tts_stats else "absentes (1 seul essai, comme la v1)")

# ---------- Synthese ----------
def split_text(text, max_chars=CHUNK_CHARS):
    """Retourne une liste [morceau, pause_en_secondes_apres]."""
    out = []
    for para in [p.strip() for p in re.split(r"\n+", text) if p.strip()]:
        start = len(out)
        for sent in [x.strip() for x in re.split(r"(?<=[.?!])\s+", para) if x.strip()]:
            parts = [p.strip() for p in re.split(r"(?<=,)\s+", sent) if p.strip()]
            cur = ""
            for p in parts:
                if cur and len(cur) + 1 + len(p) > max_chars:
                    out.append([cur, PAUSE_COMMA]); cur = p
                else:
                    cur = f"{cur} {p}".strip()
            if cur:
                out.append([cur, PAUSE_SENT])
        if len(out) > start:
            out[-1][1] = PAUSE_PARA
    final = []
    for t, pz in out:
        while len(t) > max_chars:
            cut = t.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            final.append([t[:cut].strip(), 0.12]); t = t[cut:].strip()
        if t:
            final.append([t, pz])
    return final

def synth_chunk(chunk, spk, voice, maxlenratio=10.0, threshold=0.5):
    """Plusieurs essais (le decodeur est aleatoire). On garde le premier dont la duree par
    token est normale pour cette voix : trop court = mot saute, trop long = repetition."""
    ids = processor(text=chunk, return_tensors="pt")["input_ids"].to(device)
    n_tok = ids.shape[1]
    rf = tts_model.config.reduction_factor
    cap = int(n_tok * maxlenratio / rf) * rf * HOP
    st = (tts_stats or {}).get(voice) or (tts_stats or {}).get("_global")
    tries = TRIES if st else 6                      # sans stats : on ne verifie que l'arret
    fallback, cands = None, []
    for _ in range(tries):
        with torch.no_grad():
            wav = tts_model.generate_speech(
                ids, spk, threshold=threshold, maxlenratio=maxlenratio, vocoder=vocoder
            ).cpu().numpy().astype(np.float32)
        if len(wav) >= 0.98 * cap:                  # pas de signal d'arret : souffle interminable
            if fallback is None or len(wav) < len(fallback):
                fallback = wav
            continue
        if not st or n_tok < 8:
            return wav
        spt = len(wav) / SR / n_tok
        if st["lo"] <= spt <= st["hi"]:
            return wav
        cands.append((abs(math.log(spt / st["med"])), wav))
    if cands:
        return min(cands, key=lambda c: c[0])[1]
    return fallback

def polish(wav):
    wav = np.nan_to_num(wav).astype(np.float32)
    if DENOISE and nr is not None and len(wav) > 3200:
        wav = nr.reduce_noise(y=wav, sr=SR, stationary=True, prop_decrease=0.7).astype(np.float32)
    f = min(int(0.005 * SR), len(wav) // 2)         # fondu de 5 ms : supprime les clics
    if f > 0:
        wav[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        wav[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return wav

def match_loudness(wav, target_rms=0.06):
    rms = float(np.sqrt(np.mean(wav ** 2)))
    if rms < 1e-5:
        return wav
    return np.clip(wav * min(target_rms / rms, 8.0), -1.0, 1.0)

def tts(text, voice):
    spk = torch.tensor(voice_embs[voice], dtype=torch.float32).reshape(1, -1).to(device)
    pieces = []
    for chunk, pause in split_text(text):
        chunk = normalize_text(chunk).rstrip(", ")
        if not chunk:
            continue
        if chunk[-1] not in ".?!":
            chunk += "."
        pieces += [match_loudness(polish(synth_chunk(chunk, spk, voice))),
                   np.zeros(int(SR * pause), dtype=np.float32)]
    if not pieces:
        return np.zeros(int(SR * 0.2), dtype=np.float32)
    wav = np.concatenate(pieces[:-1])                 # pas de pause finale
    peak = np.abs(wav).max()
    return wav / peak * 0.9 if peak > 1e-4 else wav

# ---------- Flask ----------
app = Flask(__name__)
lock = threading.Lock()   # un seul calcul a la fois sur le modele

@app.get("/")
def index():
    return render_template("index.html", max_chars=MAX_CHARS)

@app.post("/api/tts")
def api_tts():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    voice = FIXED_VOICE
    if not text:
        return jsonify(error="Kteb chi jomla."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Nass twil bzzaf (max {MAX_CHARS} 7rf)."), 400
    if not normalize_text(text):
        return jsonify(error="Ma l9it hta 7arf s7i7 f nass."), 400
    with lock:
        wav = tts(text, voice)
    buf = io.BytesIO()
    sf.write(buf, wav, SR, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return send_file(buf, mimetype="audio/wav", download_name="darija.wav")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
