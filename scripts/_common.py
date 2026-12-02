"""Bootstrap commun des scripts (ajoute `src/` au sys.path)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main_cli(command: str) -> int:
    """Lance la CLI Darija sur une sous-commande (utilisé par les wrappers)."""
    from darija_tts.cli import main

    argv = sys.argv[1:]
    if command and (not argv or argv[0].startswith("-")):
        argv = [command] + argv
    return main(argv)
