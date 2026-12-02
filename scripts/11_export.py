"""Étape 11 — Export du dataset TTS final (CSV + JSONL + manifeste de licences).

Usage :
    python scripts/11_export.py --help
"""
from _common import main_cli


if __name__ == "__main__":
    main_cli("export")
