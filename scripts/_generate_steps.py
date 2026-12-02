"""Générateur des wrappers d'étapes (utilisé une seule fois)."""
import pathlib

STEPS = [
    ("00_init", "init", "Crée la structure du dataset (raw / processed / splits / reports)."),
    ("01_collect_web", "collect-web", "Collecte de texte en darija depuis des sources web autorisées (robots.txt respecté)."),
    ("02_import_public", "import-public", "Import d'un dataset public (audio + transcription) avec provenance et licence."),
    ("03_normalize", "normalize", "Normalisation darija : texte original / normalisé / TTS + clés de déduplication."),
    ("04_process_audio", "process-audio", "Normalisation audio (WAV mono 22050 Hz) + métriques de qualité."),
    ("05_transcribe", "transcribe", "Transcription ASR des audios dépourvus de texte."),
    ("06_align", "align", "Alignement texte/audio et détection des anomalies."),
    ("07_dedup", "dedup", "Déduplication multi-critères (texte, audio, quasi-doublons)."),
    ("08_filter", "filter", "Filtrage final des échantillons."),
    ("09_splits", "splits", "Construction des splits train/validation/test + contrôle de fuite."),
    ("10_reports", "reports", "Statistiques, diversité et file de revue humaine."),
    ("11_export", "export", "Export du dataset TTS final (CSV + JSONL + manifeste de licences)."),
]

TPL = '''"""Étape {num} — {desc}

Usage :
    python scripts/{name}.py --help
"""
from _common import main_cli


if __name__ == "__main__":
    main_cli("{cmd}")
'''

root = pathlib.Path(__file__).resolve().parent
for name, cmd, desc in STEPS:
    num = name.split("_")[0]
    (root / f"{name}.py").write_text(TPL.format(num=num, name=name, desc=desc, cmd=cmd), encoding="utf-8")
print("généré :", len(STEPS), "wrappers")
