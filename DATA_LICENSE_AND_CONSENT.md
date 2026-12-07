# Data, model licences and consent

Status: checked on 2026-12-06 against the Hugging Face API and the cards of each source, and against the files in this project. This document describes the licences as declared by their sources. It is not legal advice, and no written permission from any source owner has been obtained.

## 1. What is licensed how

| Part of the project | Licence basis | Status |
|---|---|---|
| Source code in this repository | `LICENSE` (MIT), kept from the previous `master` | The licence file is kept on GitHub. The lab project folder on the lab PC has no copy of it. Whether MIT should also cover the lab code is a decision for the owner. |
| Datasets (audio, transcripts, metadata) | Each source's own licence (table 2) | Not covered by MIT. A dataset-level licence for the whole corpus does not exist. |
| Model weights | Each model's own licence (table 3) | Not covered by MIT. Not published in this repository. |
| Documentation (README, reports, paper) | Not stated | No licence is declared. |

The MIT text in `LICENSE` states that the code is released under MIT and that the datasets under `data/` are governed by their own licences. It does not extend to the datasets or the models.

## 2. Data sources

| Source | Declared licence (checked) | Notes |
|---|---|---|
| `atlasia/DODa-audio-dataset` (DODa) | MIT (Hugging Face metadata). Gated with automatic access. | Used in v1.0.0 and v2.0.0. The project records the licence status as `pending` because no separate written confirmation is stored. |
| DVOICE Darija | **Conflict, unresolved.** `BrunoHays/DVOICEv1.1-Darija` declares CC-BY-4.0 (its card cites Zenodo 10.5281/zenodo.5824476). The manifest in `data/processed/tts_final_v2/licenses_manifest.csv` instead records CC0-1.0 from `makiour/dvoice-Darija`, a Common Voice 11 derivative. `reports/source_discovery.md` says `makiour/dvoice-Darija` was **not collected**. | The source that actually produced the dvoice rows must be confirmed before any redistribution. |
| `anassdabaghi/tts_darija` | **Conflict, unresolved.** The card declares `apache-2.0` in its header and `cc-by-4.0` in its body. Its card says the audio and subtitles may be subject to the terms of the original sources. | The audio comes from YouTube videos. This project has not verified any right to redistribute YouTube audio, and the Apache-2.0 label does not establish that right. |
| `KandirResearch/DarijaTTS-clean` | **No licence declared** on the card. | Treated as permission unknown. Used in v2.0.0 (train split only). |
| `adiren7/darija_speech_to_text` | Apache-2.0 (Hugging Face metadata, not gated) | Excluded: conversational, multi-speaker, no consent documentation. |
| In-house human recordings (3,057 files) | Not a public licence | Excluded: no transcripts and no documented consent. |
| `ai-ssam/darija-tts-8400` | Not verified here | Synthetic speech, not included. |

The raw and processed audio are not published. The `*.wav` files are excluded from Git by `.gitignore`.

## 3. Models

| Model | Declared licence (checked) | Use in this project |
|---|---|---|
| `facebook/mms-tts-ara` (MMS, zero-shot) | CC-BY-NC-4.0 (non-commercial) | Interface only. Not published here. |
| `KandirResearch/DarijaTTS-v0.1-500M` | Apache-2.0 | Interface only. Not published here. |
| `microsoft/speecht5_tts` (base of the lab's fine-tune) | MIT | The lab's fine-tune is **local only**. The data used to fine-tune it is not documented (see `RAPPORT_PROJET.md`, open problem 6). |
| Habibi-TTS MAR (F5-TTS based) | Not verified here | Weights are on the `habibi-interface` branch as Git LFS objects, not on `master`. |
| Model A (VITS from scratch, checkpoint 6000) | Trained by the lab. Its licence depends on the training data. | Local only. Not published. |

## 4. Consent and personal data

- No in-house human recording is included in this repository. Human recordings need documented, signed consent before any use or publication, and none is recorded here.
- The paper's author contact emails are present in the public version of `paper/main.tex` (three addresses, as supplied by the authors). Each author must confirm their own address before any publication.
- Speaker keys:
  - `anass_tts_darija-*` is a source key from `configs/scratch.json` for the public dataset `anassdabaghi/tts_darija`. It is not a personal name and is kept for provenance.
  - `anass_<youtube_id>` is a speaker key built from that source key and a YouTube video ID. It links to public videos of real people. Whether the source licence covers the underlying audio is not verified.
  - Model A's checkpoint uses `anass_KdVL3URhLqw` as a fixed speaker key. Renaming it would break the checkpoint, so it has not been renamed.
- No table that maps speaker keys to real identities is published.

## 5. What was removed from the GitHub tree and where it is kept

The previous `master` contained a data-pipeline codebase (`src/`, `scripts/` stages 00–11 and `v2_*`, `tests/`, `docs/` except the files listed in section 6, speaker-split CSVs under `outputs/`). Those files are removed from the current tree. Git history keeps them: they are reachable at commit `8256ea0` and earlier, so nothing is lost. The history was not rewritten.

## 6. Files kept for legal and provenance reasons

- `LICENSE`
- `configs/sources.yaml`, `configs/licenses_verified.yaml`
- `outputs/tts_v2/NOTICE.md`, `outputs/tts_v2/dataset_version.json`
- `data/processed/tts_final_v2/NOTICE.md`, `data/processed/tts_final/licenses_manifest.csv`, `data/processed/tts_final_v2/licenses_manifest.csv`
- `docs/dataset_acquisition.md`, `docs/recording_protocol.md`

**État de vérification (2026-12-07) :** cette liste décrit les fichiers, pas une vérification complète des licences.
- Présents dans ce dossier : `configs/sources.yaml`, `configs/licenses_verified.yaml`, `outputs/tts_v2/NOTICE.md`, `outputs/tts_v2/dataset_version.json` (copies de `D:\darija-tts`, SHA-256 identiques à la source), `data/processed/tts_final_v2/NOTICE.md`, `data/processed/tts_final/licenses_manifest.csv`, `data/processed/tts_final_v2/licenses_manifest.csv`.
- Absents de ce dossier : `LICENSE`, `docs/dataset_acquisition.md`, `docs/recording_protocol.md`.
- Aucune source n'est `confirmed` dans `configs/licenses_verified.yaml` : toutes sont `pending`. Ce fichier fait foi, donc aucune licence de donnée n'est validée.
- `outputs/tts_v2/NOTICE.md` indique DVOICE comme `license_status=confirmed` (CC0-1.0), alors que `licenses_verified.yaml` le marque `pending` avec licence `unknown`, et que la section 2 ci-dessus signale un conflit CC-BY-4.0 / CC0-1.0 non résolu. Ces trois déclarations ne concordent pas ; aucune n'est retenue comme vérifiée.

## 7. Open items

1. Confirm which source produced the dvoice rows, and its licence (section 2).
2. Resolve the `anassdabaghi/tts_darija` licence conflict and verify the rights for YouTube-derived audio before any redistribution.
3. Confirm the licence of the data used to fine-tune SpeechT5.
4. Decide whether MIT applies to the lab code, and add `LICENSE` to the lab folder if so.
5. Confirm the author contact details.
