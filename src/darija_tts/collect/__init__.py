"""Sous-paquet collecte : web, datasets publics, sessions d'enregistrement."""
from .public import PublicSource, import_hf_dataset, import_local_dataset  # noqa: F401
from .recording import (  # noqa: F401
    build_prompt_sheet,
    build_speaker_card,
    load_prompt_pool,
    render_consent,
    validate_recording_session,
)
from .web import WebTextCollector, clean_html, filter_phrases, split_sentences  # noqa: F401
