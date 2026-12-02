# Organization Plan — Moroccan Darija TTS Dataset

## 1. Current structure (before migration)

- Code project: `D:\projet AI Gen` (114 files) — `src/darija_ds`, `configs`, `scripts`, `tests`, `resources`, `docs`, README, requirements, pyproject.
- Data project: `D:\darija-tts-data` (54,866 files, ~11 GB) — `raw/`, `processed/`, `splits/`, `reports/`, three `_backup_*` dirs, `quarantine/` (empty), `exports/` (empty), `.cache/` (464 MB), `.libs/` (647 MB), `pipeline5.log`.

## 2. Proposed structure

See target tree in task spec: `D:\darija-tts\` with `src/`, `configs/`, `scripts/`, `tests/`, `data/`, `outputs/`, `reports/`, `backups/`.

## 3. Source → destination mapping

- `D:\projet AI Gen\src\darija_ds\*` → `D:\darija-tts\src\darija_tts\*` (package renamed darija_ds → darija_tts; imports updated)
- `D:\projet AI Gen\configs\*` → `D:\darija-tts\configs\*`
- `D:\projet AI Gen\scripts\*` → `D:\darija-tts\scripts\*`
- `D:\projet AI Gen\tests\*` → `D:\darija-tts\tests\*`
- `D:\projet AI Gen\resources\*` → `D:\darija-tts\resources\*`
- `D:\projet AI Gen\docs\*` → `D:\darija-tts\docs\*`
- `D:\darija-tts-data\raw\{public_datasets,recordings,web}` → `D:\darija-tts\data\raw\...`
- `D:\darija-tts-data\processed\*` → `D:\darija-tts\data\processed\*`
- `D:\darija-tts-data\splits\*` → `D:\darija-tts\outputs\splits\*` (and `data/processed/splits/` for compatibility)
- `D:\darija-tts-data\reports\*` → `D:\darija-tts\reports\*` (flat + classified subfolders)
- `D:\darija-tts-data\_backup_*` → `D:\darija-tts\backups\_backup_*`
- `pipeline5.log` → `reports/phases/pipeline5.log`

## 4. Copied vs preserved vs ignored

- Copied (robocopy / Copy-Item): all code, configs, scripts, tests, resources, docs, raw, processed, splits, reports, backups, pipeline log.
- Preserved in place: original directories untouched.
- Ignored (intentionally not copied): `.cache/` (464 MB, tooling env), `.libs/` (647 MB, Python libs), `.tmp/` (empty), `quarantine/` (empty), `exports/` (empty), `raw/synthetic/` (empty), `__pycache__/`.

## 5. Conflicts

- Nested dirs created by copying into pre-existing target dirs (`configs/configs`, `scripts/scripts`, `tests/tests`) — resolved by flattening.
- Package rename `darija_ds` → `darija_tts` required updating imports; done via global replace.
- `splits_dir` config updated from `splits` to `outputs/splits`.

## 6. Hard-coded paths found

- Two script docstrings referenced `D:\darija-tts-data` (usage examples) — updated to `D:\darija-tts\data`.
- `__pycache__` bytecode contained old absolute paths — removed.
- No other hard-coded absolute paths in source.

## 7. Risks

- Large copy (~11 GB minus caches) took several minutes; verified by counts/hashes.
- Package rename could break external references; mitigated by global replace and test run.
- Some code may still expect `data/splits`; a compatibility copy was made.

## 8. Validation steps

- Python import check, pytest, config load, path resolution, metadata read, data integrity (file counts, WAV counts, hashes, row counts).