# NOTICE — Darija TTS Dataset v2.0.0

This release (`darija-tts-v2.0.0`) is a curated compilation of Moroccan Darija
speech recordings. It extends `darija-tts-v1.0.0` with additional public
recordings and with re-validated samples from the project's own pipeline.

The exact composition, counts, and hours are in `statistics.json` and
`dataset_version.json`.

## Sources and attribution

### 1. DODa — Moroccan Darija Speech Dataset (`atlasia/DODa-audio-dataset`)

- Used in v1.0.0 and retained in v2.0.0.
- Source: AtlasIA, 2025.
- License declared by the project metadata: MIT.
- `license_status` in this release: `pending` (inherited from v1; no separate
  written confirmation is bundled here).
- Attribution: "AtlasIA — Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025".

### 2. Dvoice (`dvoice_darija`)

- Used in v1.0.0 and retained in v2.0.0.
- License declared: CC0-1.0; `license_status=confirmed`.
- Speaker identity is not published by the source; rows use `speaker_id=unknown`.

### 3. `anassdabaghi/tts_darija`

- New in v2.0.0.
- Public Hugging Face dataset of YouTube-derived Darija subtitles and 16 kHz audio.
- **License conflict:** the dataset card declares `apache-2.0`, while the README
  declares `cc-by-4.0`. This release records both and sets
  `license_status=conflicting`. No commercial permission is claimed.
- Audio paths encode a YouTube video ID; it is used as a provenance and grouping
  key, not as a verified speaker identity.
- Transcripts are source-provided subtitles, not independently verified.

### 4. `KandirResearch/DarijaTTS-clean`

- New in v2.0.0 (train split only; the source test split was deliberately not ingested).
- Public Hugging Face dataset.
- **No license is declared** in the dataset card. It is therefore treated as
  "permission unknown" for redistribution and commercial use, even though the
  files are publicly downloadable.
- No speaker, channel, or video metadata is published.
- Transcripts are source-provided, not independently verified.

## What is not included

- `adiren7/darija_speech_to_text` and its mirror: conversational multi-speaker
  audio above the duration policy; no consent documentation.
- The 3,057 in-house human recordings: no transcripts and no documented consent.
- `ai-ssam/darija-tts-8400`: synthetic speech, not real recordings.
- Gated datasets: no credentials were used or invented.
- MGB-5, Casablanca, and other paid or no-derivatives sources.

## Verification status

- Audio: automatically validated for format, duration, quality score, SNR,
  silence, clipping, and exact duplicates.
- Text: Arabic-script and speech-rate checks only. Text from YouTube-derived
  corpora carries `text_verified=false` and
  `transcription_status=source_subtitle_unverified`.
- Speaker identity: verified only for the DODa/Dvoice labels inherited from v1;
  all other rows use `speaker_id=unknown`.
- No human listening pass was performed for v2.0.0.

## Licensing statement

License information is provided as metadata for transparency. It is not legal
advice. Several sources do not state a license, and one states two conflicting
licenses. Anyone redistributing or commercialising this compilation must review
the original source terms themselves. The maintainers of this release do not
grant any additional rights to the underlying recordings.
