# Darija TTS - Flask

## 1. Jib l-model men Drive
Men `MyDrive/darija_tts_lab/run_xxxxxxxx/` nssakh:
- dossier `final/`  -> `model/final/`
- fichier `voices.npz` -> `model/voices.npz`

(Ila ma kaynach `final/`, 7ett dossier `checkpoints/checkpoint-XXXX` f blastou w smmih `final`.)

## 2. Installi w lanci
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    python app.py
Iftah http://localhost:5000

L-merra l-oula kaytsella7 `microsoft/speecht5_tts` w `speecht5_hifigan` men Hugging Face (khass internet).

## 3. Production
    gunicorn -w 1 --threads 2 -t 120 -b 0.0.0.0:8000 app:app
Khdem b worker wa7ed (`-w 1`) bach l-model ma ytcharjach bzzaf f RAM.

## API
    curl -X POST localhost:5000/api/tts -H "Content-Type: application/json" \
         -d '{"text":"salam, kifach nta?","voice":"voix_1"}' -o out.wav

## v3 (notebook Darija_TTS_v3)
Men Drive nssakh:
- `final_v2/`      -> `model/final/`   (fih deja `tts_stats.json`)
- `voices_v2.npz`  -> `model/voices.npz`
- `vocoder_v3/`    -> `model/vocoder/` (ila ma kaynach, kaykhdem b vocoder dyal Microsoft)

Nass twil: `MAX_CHARS` (2000 par defaut). Production: `gunicorn -w 1 --threads 2 -t 900 -b 0.0.0.0:8000 app:app`.
Options: `TRIES=2` (CPU), `DENOISE=0` (ila s-sawt mkhnouq), `VOCODER_DIR=...`.
