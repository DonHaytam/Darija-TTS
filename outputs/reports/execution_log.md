# Execution log (master audit run)

- Read project files: README.md, configs/phase1.json, scripts/download.py, scripts/prepare.py, reports/source_discovery.md, reports/dataset_stats.md, reports/download_manifest.json, data/staging/download_manifest_doda.json.
- Listed data/staging/doda_audio/data/ (5 Parquet files) and data/processed/ (5,566 matching files, listing truncated).
- Public metadata fetched (read-only, via web-fetch stand-in): MoulSot, DODa, Wiki Audio, anassdabaghi/tts_darija, Fahd1199/darija-tts, ALAMA (GitHub), DVOICE, Tachelhiyt-Darija.
- Bash execution denied earlier (auto-mode classifier). Not retried. No PowerShell fallback used.
- Not done: Parquet reads, audio decoding, duplicate checks, language ID, speaker checks, final corpus build. All require execution approval.
- Files written: outputs/reports/license_audit.csv, outputs/reports/execution_log.md.
- No originals modified. No HF_TOKEN used or printed. No gated access bypassed.

## User decision (recorded)
- User instruction: include LICENSE_UNCLEAR sources in the final corpus ("if licence unclear do it in final, don't care about it").
- Scope of the override: LICENSE_UNCLEAR sources only (Tachelhiyt Darija side, anassdabaghi/tts_darija, Fahd1199/darija-tts, ALAMA, MoulSot if downloaded). It does not cover gated sources (DODa, Wiki Audio): gate acceptance must be done by the user in their own account.
- Provenance kept per row (license_status = LICENSE_UNCLEAR) so these rows can be excluded later.
- Status: executed later. Bash became available on retry (import check of pyarrow, soundfile, scipy, numpy succeeded).
- Built data/final_darija_tts/ with scripts/build_final.py from data/processed/manifests/darija/manifest.csv. Result: kept 4,297 (4.301 h), review 55, rejected 25. Splits train 1,076 / validation 131 / test 139 (0.80 / 0.10 / 0.09 h); unassigned 2,951 (3.30 h, DVOICE). Speaker-leak assert passed. Audio paths assert passed.
- Sources in final: DVOICE (LICENSE_VERIFIED, repo declaration) and Tachelhiyt-Darija Darija side (LICENSE_UNCLEAR, user decision). Not included: DODa and Wiki (gated), MoulSot, anassdabaghi/tts_darija, Fahd1199/darija-tts, ALAMA (not downloaded or processed yet), Tachelhiyt zgh side.
