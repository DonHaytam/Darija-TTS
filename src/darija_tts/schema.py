"""Schémas de données : metadata.csv, speakers.csv, rapports.

Les colonnes listées ici sont la source de vérité pour tous les scripts.
"""
from __future__ import annotations

# --------------------------------------------------------------------------- #
# Métadonnées principale (une ligne = un utterance)
# --------------------------------------------------------------------------- #
METADATA_COLUMNS: list[str] = [
    "id",
    "text_original",
    "original_text",
    "text_normalized",
    "text_tts",
    "text_arabizi",
    "text_key",
    "text_key_roman",
    "script",
    "norm_confidence",
    "audio_path",
    "audio_path_local",
    "speaker_id",
    "gender",
    "consent_status",
    "duration",
    "sample_rate",
    "channels",
    "num_samples",
    "language",
    "dialect",
    "dialect_region",
    "source",
    "source_group",
    "source_detail",
    "source_url",
    "data_type",
    "is_synthetic",
    "license",
    "license_url",
    "license_verified",
    "attribution_required",
    "attribution_text",
    "audio_quality",
    "audio_quality_score",
    "audio_quality_flags",
    "transcription_quality",
    "transcription_source",
    "transcription_status",
    "audio_status",
    "asr_transcript",
    "align_score",
    "align_flags",
    "sentence_type",
    "style",
    "formality",
    "has_number",
    "has_date",
    "has_proper_noun",
    "is_code_switched",
    "num_speakers",
    "overlap_ratio",
    "asr_usability_score",
    "tts_ready",
    "darija_score",
    "num_tokens",
    "split",
    "review_status",
    "review_flags",
    "notes",
]

# --------------------------------------------------------------------------- #
# Locuteurs (une ligne = un speaker)
# --------------------------------------------------------------------------- #
SPEAKER_COLUMNS: list[str] = [
    "speaker_id",
    "gender",
    "age_range",
    "dialect_region",
    "language",
    "voice_type",
    "speech_style",
    "recording_environment",
    "microphone",
    "sample_rate",
    "consent_status",
    "consent_reference",
    "consent_date",
    "consent_scope",
    "can_publish",
    "can_commercialize",
    "anonymize",
    "num_utterances",
    "total_duration",
    "notes",
]

# --------------------------------------------------------------------------- #
# Journal de qualité / file de revue
# --------------------------------------------------------------------------- #
QUALITY_COLUMNS: list[str] = [
    "id",
    "stage",
    "check",
    "severity",          # info | warn | error | block
    "value",
    "threshold",
    "message",
    "auto_action",      # keep | flag | drop | review
    "needs_human_review",
]

REVIEW_COLUMNS: list[str] = [
    "id",
    "audio_path",
    "text_original",
    "text_normalized",
    "speaker_id",
    "source",
    "data_type",
    "license",
    "duration",
    "issues",
    "issue_count",
    "priority",
    "review_status",    # pending | accepted | rejected | fixed
    "reviewer",
    "review_notes",
]

# --------------------------------------------------------------------------- #
# Vocabulaires contrôlés
# --------------------------------------------------------------------------- #
DATA_TYPES = [
    "human_recording",   # enregistrements internes consentis
    "public_dataset",    # dataset public (audio + texte)
    "web_speech",        # audio autorisé récupéré sur le web
    "web_text",          # texte-only issu du web
    "synthetic_tts",     # généré par un TTS
]

LANGUAGES = ["ar", "ary", "zgh", "fr", "en", "mul"]

DIALECTS = [
    "moroccan_darija",
    "moroccan_darija_standard",
    "moroccan_arabic_speaking",
    "undetermined",
]

LICENSE_FAMILIES = [
    "consented",          # consentement individuel
    "CC0-1.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0",
    "CC-BY-NC-ND-4.0",
    "ODC-BY-1.0",
    "research_only",
    "unknown",
]

SPEECH_STYLES = [
    "read_speech",
    "conversational",
    "dialogue",
    "narration",
    "emotional",
    "whisper",
    "code_switched",
    "unspecified",
]

VOICE_TYPES = [
    "male",
    "female",
    "child",
    "unspecified",
]

RECORDING_ENVIRONMENTS = [
    "studio",
    "treated_room",
    "home_quiet",
    "home_noisy",
    "office",
    "field",
    "mobile",
    "unknown",
]

MICROPHONES = [
    "lavalier",
    "dynamic",
    "condenser",
    "usb",
    "headset",
    "smartphone",
    "unknown",
]

CONSENT_STATUSES = [
    "signed",
    "pending",
    "withdrawn",
    "unknown",
]

SPEECH_TYPES = [
    "question",
    "statement",
    "negation",
    "command",
    "exclamation",
    "fragment",
    "unknown",
]

FORMALITY_LEVELS = ["formal", "neutral", "informal", "unknown"]

REVIEW_STATUSES = ["pending", "accepted", "rejected", "fixed", "not_required"]
