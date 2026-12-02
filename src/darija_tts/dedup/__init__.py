"""Sous-paquet déduplication."""
from .dedup import (  # noqa: F401
    DedupResult,
    Deduplicator,
    DuplicateGroup,
    MinHashIndex,
    audio_md5,
    duplicate_report_rows,
    fingerprint_similarity,
    spectral_fingerprint,
)
