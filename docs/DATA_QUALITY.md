# Data Quality Policy

## Usable sample criteria
1. Readable audio file.
2. Non-empty, verified transcription.
3. Normalized Darija text present.
4. Valid speaker id or explicit `unknown`.
5. Valid duration (0.6–20 s).
6. Acceptable audio quality (no severe clipping, noise, overlap).
7. Correct audio/text correspondence.
8. No unresolved technical/transcription problem.
9. Not a duplicate.

## Excluded from final dataset
Empty text, missing/corrupt audio, pending/unverified transcription, audio/text mismatch, poor quality, duplicates, incomplete samples, multi-speaker overlap (adiren7), human recordings without transcription.

## Speaker policy
- Never fabricate gender, age, accent, region.
- Infer gender only from documented speaker IDs (e.g. doda_f/m); otherwise `unknown`.
- Never merge speakers based on voice similarity.
- Samples without reliable speaker ID are kept only if technically/textually valid, marked `speaker_id=unknown`.