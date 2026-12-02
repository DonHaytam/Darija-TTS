# Data Collection Policy — Moroccan Darija TTS Dataset

## Core rule
Only good data. Quantity never takes priority over quality.

## Required fields for every new sample
1. Valid, readable audio file (WAV, mono, consistent sample rate, preferably 24 kHz).
2. Accurate Moroccan Darija transcription.
3. Original text preserved.
4. Normalized Arabic-script text.
5. Final TTS text.
6. Speaker ID when available.
7. Speaker description based on documented information.
8. Accent and region when known.
9. Correct audio/text correspondence.
10. Acceptable audio quality (no clipping, no heavy noise, no overlap).
11. Valid duration (0.6–20 s).
12. No duplicate recording.
13. Complete provenance metadata (source, URL, license, collection date).

## Recording conditions
Clean room, minimal background noise, no music or overlapping speech, clear pronunciation, natural Moroccan Darija, consistent equipment/settings, natural speaking speed, no clipping, no voice alteration.

## Validation checklist before adding to canonical dataset
- Audio opens and is non-corrupt.
- Duration within bounds.
- Text non-empty and matches audio.
- Normalized text present.
- No unresolved review flags.
- Speaker linked or marked unknown.
- No duplicate audio/text.
- Provenance complete.

New raw recordings are stored under `data/raw/` and processed separately. They never enter `outputs/tts_final/` automatically.