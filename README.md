# Moroccan Darija TTS Dataset — Construction Pipeline

Data-engineering pipeline that builds a clean, traceable, legally gated corpus of
Moroccan Darija (Moroccan Arabic) speech for text-to-speech training.
**No model training is performed in this repository** — it stops at dataset preparation.

## Purpose

Moroccan Darija is written in several incompatible ways (`شنو كدير؟` / `Chno katdir?`).
This project enforces a single canonical Arabic orthography while preserving the
Arabizi form, and produces a speaker-disjoint, license-gated TTS corpus.

## Repository layout

```
src/        Python package (darija_tts)
configs/    pipeline.yaml, default.yaml, sources.yaml, licenses_verified.yaml
scripts/    stage scripts (00_init … 11_export)
tests/      pytest suite
data/       raw / interim / processed (audio, metadata, human_work, tts_final*)
outputs/    generated splits and final exports
reports/    QC, licensing, leakage, statistics, phase reports
backups/    dated snapshots (never deleted)
```

Code and data are deliberately separated; large audio/raw datasets are gitignored
(see `.gitignore`).

## Pipeline

```
normalize → process_audio → ASR → align → dedup → filter → splits → reports → export
```

Legal gates at export: verified license, resolved review flags, approved audio,
verified transcription, signed consent for human speakers.

## Speaker-disjoint splits

Each DODa speaker appears in exactly one split (train/validation/test), so
evaluation measures generalization to unseen voices. Leakage checks cover
speaker, audio MD5, and text overlap.

## Provenance & licensing

Every row carries `source`, `license`, `source_url`, `data_type`, quality and
review status. Attribution is enforced via `licenses_manifest.csv` + `NOTICE.md`.
DODa is MIT (research scope, commercial use not confirmed); dvoice is CC0;
adiren7 is Apache-2.0 but `tts_ready=false` (conversational, not TTS-ready).

## Current corpus status

### v1.0.0 (frozen)

- 4,745 utterances, ~3.21 h
- 4,597 DODa (7 speakers) + 148 dvoice (no speaker IDs)
- Split: train 2,467 / validation 1,440 / test 838
- Research/academic use only; NOTICE.md present

### v2.0.0 (current technical release)

- 43,722 utterances, 35.0254 h, 4 sources (DODa, DVoice, anassdabaghi, KandirResearch)
- 67 metadata columns; 8 speaker IDs; 15,823 speaker groups
- Sources: DODa 5,150 + DVoice 158 authorized (human-verified transcripts);
  anassdabaghi 22,781 + KandirResearch 15,633 source-trusted (bulk accepted, legal status conflict/unresolved)
- Split: train 34,977 / validation 4,372 / test 4,373 (from the 43,722 technical candidate pool)

Note: the 4,771 flag-free rows approved for export were approved by an explicit
owner decision ("DO IT"), not by a per-sample human listening review.

## Excluded from the current export

- 702 rows with unresolved review flags
- 26 adiren7 rows blocked by consent
- 3,057 human recordings (textless, pending transcription and consent)
- wiki_darija_audio, goud_ma (licenses pending)

## Technical acceptance vs legal status — IMPORTANT

- Technical acceptance (`technical_status = accepted`) is a **data-quality** judgment:
  audio approved, duration valid, text present, no duplicates.
- Source trust (`source_trust_status = source_trusted`) reflects accepted source
  transcripts (bulk acceptance or approved human/expert gates).
- Legal status (`legal_status = authorized / conflict / unresolved / unknown`) is a
  **separate, independent** axis and is never rewritten or falsified.
- Training eligibility (`training_eligibility = eligible / ineligible`) is the final
  technical gate applied before a subset enters a training export.

**WARNING:** the 43,722 technically accepted records are **not all legally authorized**
for model training. Legal status remains `conflict` (anassdabaghi: Apache-2.0 vs CC-BY-4.0)
or `unresolved` (KandirResearch: license not declared) for the source-trusted sources, and
only the DODa + DVoice subset holds legal authorization (MIT / approved).

## Which datasets are not publicly redistributed

- Raw audio corpora and large raw datasets are gitignored and not published.
- The license-conflict (22,781) and license-unresolved (15,633) source-trusted records
  are not cleared for redistribution and are **not** part of the authorized training set.

## How to request or obtain access

Access to raw/source datasets may be subject to source terms, gated accounts or
consent requirements. Where permission is not granted, recordings remain excluded
from any public training export. Human recordings additionally require documented
consent and transcription before use.

## Known limitations

- Small corpus (~3.21 h for v1; 35.0254 h technical for v2), DODa-dominated.
- dvoice has no speaker IDs → utterance-level split.
- Human corpus (5.16 h, 33 speakers) unusable for TTS until transcribed/consented.
- Human recordings (3,057) pending consent/transcription.
- Gated sources require human action (e.g. Hugging Face account terms).

## How to run

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/03_normalize.py --root data
# … see scripts/ and docs/
```

## Tests

```bash
python -m pytest tests -q   # 113 passed
```

## Final dataset (v1.0.0)

- Location: `outputs/tts_final/`
- Version: `darija-tts-v1.0.0` (see `dataset_version.json`)
- 4745 utterances, 3.211 h, 8 speakers, 2 sources.
- Splits: `outputs/splits/` (train 2467 / validation 1440 / test 838).

## Canonical locations (after cleanup)

- **Configuration:** `configs/pipeline.yaml` is the single source of truth
  (`configs/default.yaml` is kept only for backward compatibility).
- **Splits:** `outputs/splits/` (`train.csv`, `validation.csv`, `test.csv`).
- **Final export:** `outputs/tts_final/` (`dataset.csv`, `dataset.jsonl`,
  `licenses_manifest.csv`, `NOTICE.md`).
- **Reports:** `reports/` with classified subfolders `qc/`, `licensing/`,
  `leakage/`, `statistics/`, `phases/`.

## Export gate behavior

License verification no longer blocks technical export: a technically valid
row with an unverified license can be exported. License provenance is
preserved (`license`, `source`, `source_url`, `license_verified`,
`license_status`) and a `reports/license_warnings.csv` lists sources with
non-confirmed licenses. Export summary reports
`n_license_confirmed / n_license_restricted / n_license_unknown`.

Gates that remain mandatory: `review_status == approved`, no unresolved
review flags, audio approved, transcription verified, signed human consent,
`tts_ready == true`, valid duration, and other technical quality checks.

Removing the license gate allows technical export only; it does **not**
grant additional usage or redistribution rights.

## Data location

All data lives under `data/` and `outputs/`. Raw datasets and audio are
gitignored; lightweight reproducibility artifacts (metadata.csv, splits,
licenses_manifest.csv, NOTICE.md, reports, configs) are kept.

## Laboratory documentation

The local TTS laboratory (interface, models, installation and evaluation) is documented in [LAB_README.md](LAB_README.md). The corpus governance, licence gates and consent rules above remain the reference for this repository.
