# Dataset Schema — Moroccan Darija TTS

## Canonical metadata: `outputs/tts_final/metadata.csv` (60 columns)

Sample identification: sample_id, audio_path, source, source_id, dataset_split

Text: text_original, text_normalized, text_tts, text_arabizi, language, dialect, text_verified, transcription_status

Audio: audio_format, sample_rate, channels, duration_seconds, audio_quality, audio_quality_status, audio_status

Speaker: speaker_id, speaker_description, speaker_gender, speaker_age_range, speaker_accent, speaker_region, speaker_voice_characteristics, speaker_metadata_status

Provenance: source_name, source_url, license, license_status, attribution, collection_date

Quality: review_status, quality_flags, duplicate_status, tts_ready, exclusion_reason

## speakers.csv
speaker_id, speaker_description, speaker_gender, speaker_age_range, speaker_accent, speaker_region, speaker_voice_characteristics, num_utterances, total_duration_seconds, metadata_status

## manifest.jsonl
One JSON object per sample: sample_id, audio, text, text_original, text_normalized, speaker_id, duration, source, license, license_status, split.

Missing information is stored as `unknown`, `not_provided`, or empty — never fabricated.