# Phase 1 dataset statistics

Generated from `reports/dataset_stats.json` by `scripts/prepare.py` (full run). All counts are from the pipeline output. Hours are summed `duration_s` of kept rows (`pass` + `flagged`).

## Per source

| Group | Source | Rows | Pass | Flagged | Rejected | Hours kept |
|---|---|---|---|---|---|---|
| darija | DVOICE Darija v1.1 (CC-BY-4.0) | 2,991 | 2,951 | 16 | 24 | 3.315 |
| darija | Tachelhiyt-Darija, Darija side (MIT) | 1,386 | 1,346 | 39 | 1 | 1.031 |
| tachelhiyt | Tachelhiyt-Darija, Tachelhiyt side (MIT) | 1,386 | 1,127 | 78 | 181 | 1.016 |

Darija group total: 4,377 rows, 4,297 pass, 55 flagged, 25 rejected, 4.346 h kept.

## Splits (speaker-independent, 80/10/10 target)

| Group | Split | Rows | Hours | Speakers |
|---|---|---|---|---|
| darija | train | 1,106 | 0.829 | 13 |
| darija | validation | 135 | 0.107 | 5 |
| darija | test | 144 | 0.095 | 7 |
| darija | unassigned (DVOICE, no speaker field) | 2,967 | 3.315 | 0 |
| tachelhiyt | train | 967 | 0.821 | 13 |
| tachelhiyt | validation | 123 | 0.108 | 6 |
| tachelhiyt | test | 115 | 0.086 | 6 |

Split ratios by speaker-known rows: darija 1106/135/144 of 1385 (79.9%/9.7%/10.4%); tachelhiyt 967/123/115 of 1205 (80.2%/10.2%/9.5%).

## Rejections and flags

| Group | Reason | Count |
|---|---|---|
| darija | duplicate_audio_of (exact duplicate of an earlier row) | 24 |
| darija | placeholder_transcript (`nan`) | 1 |
| darija | no_letters (flagged, kept) | 16 |
| darija | clipping (flagged, kept) | 39 |
| tachelhiyt | duplicate_audio_of | 180 |
| tachelhiyt | placeholder_transcript | 1 |
| tachelhiyt | clipping (flagged, kept) | 78 |

No unreadable audio, no non-finite samples, no out-of-range durations, no silent clips, no `mostly_silence` flags in this run.

## Audio

- Durations of kept rows: darija 0.575 to 10.841 s (mean 3.59 s); tachelhiyt 1.091 to 8.627 s (mean 3.03 s).
- Original sample rates (decoded): darija 44100 Hz (2,317 rows) and 48000 Hz (2,035); tachelhiyt 48000 Hz (900) and 44100 Hz (305).
- Output: every kept WAV is 16000 Hz, mono, PCM_16. Checked on 200 random files per group, 0 violations.

## Verification

- Speaker-leak check: each speaker ID maps to one split in both groups (0 violations).
- Unit tests: `python -m pytest -q tests` (see results section in the final report).
- Smoke test: 300 items per source/side through the same code path (`data/sample/`).
