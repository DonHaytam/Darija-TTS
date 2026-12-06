# Moroccan Darija TTS: lab project

Local lab to collect Darija speech data, test several zero-shot and fine-tuned TTS models on a CPU-only Windows PC, and compare them in one web interface.

**Status (verified on this PC):** 44 tests pass (`python -m pytest -q tests`). The interface runs at `http://127.0.0.1:7860`. Output quality is **not** judged by code: each model must be listened to.

## Layout

```
tools/tts_test_gui.py        web interface (stdlib HTTP server, one page, all models in one menu)
tools/model_a_synthesize.py Model A inference (runs in the Coqui environment, called by the interface)
tests/                     unit tests (interface, data scripts, Colab helpers, speaker audits)
scripts/                   data pipeline: download, prepare, split, speaker audit and clustering, builds
colab/                     Colab notebook and helpers (checkpointing, dataset preparation)
configs/                   phase1.json, scratch.json, speaker_discovery.json
models/                    model weights used by the interface (not in git unless listed below)
data/                      habibi_ref/ (reference clip), processed/ (metadata and corpora; audio is not published)
reports/                   source discovery, download manifests, dataset statistics, evaluation samples
outputs/reports/           execution log and licence audit of the data work
```

## Models in the interface

| Menu entry | Model | Where it runs | Input | Notes |
|---|---|---|---|---|
| MMS Arabic, zero-shot | `facebook/mms-tts-ara` (VITS, CC-BY-NC-4.0) | this venv, CPU | Arabic script | fastest of the set |
| DarijaTTS 500M | `KandirResearch/DarijaTTS-v0.1-500M` (Apache-2.0) | `envs\darijatts`, bfloat16 | Arabic script | about 20x slower than MMS on CPU (median latency 30 s vs 1.4 s) |
| SpeechT5 fine-tuned, voice 1 / 2 / 3 | SpeechT5 fine-tuned by us to step 4001 (`models\speecht5-darija`) | `envs\darijatts`, CPU | Latin-letter Darija (e.g. `salam, kifach nta?`) | one model, three speaker embeddings from `voices.npz`; dropout is active at inference, so the same text can give different audio |
| Model A, from scratch | VITS trained from scratch by us (checkpoint 6000, `models\model-a-vits-scratch`) | Coqui env `~\envs\coqui`, CPU | Arabic script only | fixed speaker `anass_KdVL3URhLqw`; about 7x slower than real time (real-time factor 7.1) because the 1 GB checkpoint reloads on each request |
| Habibi-TTS MAR | `SWivid` F5-TTS based, Moroccan Darija | `envs\habibi`, CPU | Arabic script | about 40x slower than real time; needs about 3 GB free RAM, otherwise it crashes |
| Habibi-TTS DODA, Golha | not installed (6 GB and ~2 GB base models) | — | — | listed, refused with a message |

Limits shown to the user: 300 characters per request. Model A and SpeechT5 do not handle the other script; the interface refuses such input with a message.

## Run

From the project folder (the environments sit next to it, in `..\envs`):

```
..\envs\darijatts\Scripts\python.exe tools\tts_test_gui.py
```

Then open `http://127.0.0.1:7860`. Model A needs the Coqui environment (`~\envs\coqui`, with `coqui-tts==0.27.3`, `transformers==4.45.2`, CPU torch 2.4.1). Habibi needs `envs\habibi` (torch below 2.9, `habibi-tts==0.1.3`). If an environment is missing, the interface says which one.

Tests: `python -m pytest -q tests` (main Python 3.10 with pytest). With the local `models/` folder: 44 pass. On a fresh clone without `models/`: 31 pass and 2 files fail at import (`tests/test_build_final_v4.py`, `tests/test_zero_shot_gui.py`), because the code reads `models/mms-tts-ara/vocab.json` when it is imported. This is a known issue; see `RAPPORT_PROJET.md`, section 17.

## Data pipeline

- `scripts/download.py` and `scripts/prepare.py`: fetch licensed public Darija sources, convert to 16 kHz mono WAV, check quality, dedupe, split (see `reports/source_discovery.md`).
- Speaker work: `audit_speaker_ids.py`, `cluster_speakers.py`, `extract_speaker_embeddings.py`, `validate_speaker_clusters.py`, `speaker_quality_report.py`, `split_scratch*.py`.
- Builds: `build_final.py`, `build_final_v4.py`. Colab preparation: `colab/prepare_colab_dataset.py`.

Raw and processed audio stay local: they are large, and some sources forbid redistribution. Licences per source are in `reports/source_discovery.md` and `data/processed/*/licenses_manifest.csv`.

## Limits and risks

- SpeechT5 and Model A produce speech with **low-level background noise** before and after some sentences (measured, not fixed). Listen before using them.
- Model A's vocabulary is Arabic: Latin letters are dropped silently by the model, so transliterated input does not work for it.
- Habibi can crash with an access violation when free RAM is below about 3 GB; close other applications first.
- Model weights are not in this repository. Where they can be obtained is listed under "Obtaining the models" below.
- Model weights and data are not covered by the repository's code licence. Check each licence before any public use: see [DATA_LICENSE_AND_CONSENT.md](DATA_LICENSE_AND_CONSENT.md).

## Obtaining the models

| Model | Source |
|---|---|
| MMS Arabic | Hugging Face `facebook/mms-tts-ara` (CC-BY-NC-4.0) |
| DarijaTTS 500M | Hugging Face `KandirResearch/DarijaTTS-v0.1-500M` (Apache-2.0), with the codec `OuteAI/wavtokenizer-large-75token-interface` |
| Habibi-TTS MAR | Git LFS object `models/habibi-mar/Specialized/MAR/model_100000.safetensors` on branch `habibi-interface`, not on `master` |
| SpeechT5 fine-tune, Model A | Not published. Only on the lab PC. Without the local folder, the model cannot load; the interface has no explicit check for it. |

## Licences and consent

See [DATA_LICENSE_AND_CONSENT.md](DATA_LICENSE_AND_CONSENT.md) for the licence of each dataset and model, the unresolved conflicts (DVOICE, `anassdabaghi/tts_darija`), and the consent status.
