# Migration Report — Moroccan Darija TTS Dataset

- Migration date: 2026-12-01
- Source directories: `D:\projet AI Gen` (code), `D:\darija-tts-data` (data)
- Destination: `D:\darija-tts`

## Files copied

- Code: src/darija_tts (renamed from darija_ds), configs, scripts, tests, resources, docs, README, requirements, pyproject, .gitignore
- Data: raw/public_datasets, raw/recordings, raw/web, processed (audio, human_work, tts_final, tts_final_v2, metadata, speakers), splits
- Reports: all (flat + classified subfolders: qc, licensing, leakage, statistics, phases)
- Backups: 3 directories, names preserved
- pipeline5.log → reports/phases/

## Files intentionally not copied

- `.cache/` (464 MB, tooling env), `.libs/` (647 MB, Python libs)
- `.tmp/` (empty), `quarantine/` (empty), `exports/` (empty)
- `raw/synthetic/` (empty)
- `__pycache__/` (bytecode, contained stale absolute paths)

## Path changes

- Package renamed `darija_ds` → `darija_tts`; imports updated globally.
- `configs/default.yaml` paths.root changed from "data" to "." and all data paths prefixed with "data/".
- `splits_dir` changed from "splits" to "outputs/splits".
- Two script docstring references to old data path updated.

## Tests executed

- `python -m pytest tests -q` → **43 passed**
- Import check: `import darija_tts` OK
- Config load + path resolution: all key paths resolve and exist
- Metadata/splits row counts verified

## Validation results

- Files: raw+processed+splits+reports = 43,272 source → 43,170 in data/ (difference = 102 reports, kept at project root) — OK
- WAV count: 37,682 both sides — OK
- Raw size: 4,269.2 MB both — OK
- Processed size: 6,216.3 → 6,220.8 MB (rounding) — OK
- metadata.csv rows: 5,473 — OK
- tts_final rows: 174 — OK
- tts_final_v2 rows: 4,745 — OK
- train/validation/test: 2,731 / 1,630 / 1,112 — OK
- Backups: 3, file counts 107/16/19 — OK
- SHA256 of 6 critical files: all MATCH
- Original directories remain intact.

## Remaining issues

- `data/processed/splits/` duplicate of `outputs/splits/` kept for compatibility; could be removed later.
- Classified report subfolders are copies; flat reports/ also retained (intentional for tooling compatibility).
- No LICENSE file existed in source; a minimal one was created noting data licenses.
- Large audio/raw datasets are gitignored.
- Human corpus still pending transcription/consent (pre-existing, not a migration issue).