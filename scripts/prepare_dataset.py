"""Prépare le dataset pour la campagne d'enregistrement humain.

Crée tout ce qui doit exister AVANT que les locuteurs n'enregistrent :
  * l'arborescence du dataset ;
  * les fiches de locuteur (cartes) pré-enregistrées en `pending` ;
  * les formulaires de consentement (FR + darija) ;
  * les fiches de lecture (jeux de prompts équilibrés) ;
  * un modèle de manifeste à remplir ;
  * une fiche d'instructions pour l'équipe d'enregistrement ;
  * le registre de validation des licences (vide, à remplir).

Usage :
    python scripts/prepare_dataset.py --root data --speakers 15
    python scripts/prepare_dataset.py --root data --regions casablanca,rabat,marrakech
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from darija_tts.collect.ingest import build_manifest_template  # noqa: E402
from darija_tts.collect.recording import (  # noqa: E402
    build_prompt_sheet,
    build_speaker_card,
    load_prompt_pool,
    render_consent,
)
from darija_tts.config import load_config  # noqa: E402
from darija_tts.utils import ensure_dir  # noqa: E402

MANIFEST_COLUMNS = [
    "id", "text_original", "speaker_id", "audio_path_local", "source",
    "source_detail", "data_type", "license", "license_url", "license_verified",
    "language", "dialect", "dialect_region", "style", "gender",
    "consent_status", "transcription_source",
]

REGIONS = ["casablanca", "rabat", "marrakech", "fes", "tanger", "agadir",
           "meknes", "oujda", "essaouira", "laayoune"]

INSTRUCTIONS = """# Instructions pour l'équipe d'enregistrement

Ce dossier contient tout le nécessaire pour enregistrer les voix en darija
marocaine. Merci de suivre ces règles à la lettre : la qualité du corpus
dépend autant de la discipline d'enregistrement que du matériel.

## 1. Matériel

- Micro **condensateur** ou **lavailier** (le nearer, le meilleur).
- Distance bouche / micro : **15 à 20 cm**, micro légèrement de côté (45°)
  pour éviter les « plosives ».
- **Désactivez** toute réduction de bruit, tout AGC, toute compression.
- Format : **WAV**, mono ou stéréo, **24 bits**, 48 000 Hz (ou plus).
- Pièce calme : rideaux ou tapis, porte fermée, pas de ventilateur, pas de
  frigo, pas de rue audible. En cas de bruit irréductible : changez de pièce.

## 2. Déroulé d'une session (≈ 45 min)

1. **Consentement** : lire le formulaire `consent_<speaker>.md` (FR + darija),
   le signer, et noter la date. Sans consentement signé, l'enregistrement
   n'est pas intégrable au dataset.
2. **Fiche locuteur** : renseigner genre, tranche d'âge, région, type de voix,
   style de parole, environnement, micro.
3. **Calibration** : 10 s de silence, puis 10 s de parole continue.
4. **Lecture** : ouvrir `prompts_<speaker>.csv` et lire les phrases **dans
   l'ordre**, une fois chacune, à vitesse naturelle, **sans se préparer**.
   - Pause de **2 secondes** entre deux phrases (le silence permet de
     découper automatiquement le signal).
   - Si vous trébuchez sur un mot, reprenez simplement la phrase
     depuis le début : le fichier raté sera supprimé.
5. **Conversation libre** (5 min) : discuter normalement. C'est la parole la
   plus naturelle et la plus utile du corpus.
6. **Calibration finale** : identique à l'étape 3.

## 3. Organisation des fichiers

```
raw/recordings/
├── spk001/
│   ├── prompts_spk001.csv      # ce que vous lisez
│   ├── consent_spk001_fr.md    # à signer
│   ├── consent_spk001_ar.md
│   ├── spk001_p0000.wav        # vos enregistrements
│   ├── spk001_p0001.wav
│   └── ...
├── spk002/
└── manifest.csv                # index (généré automatiquement)
```

Nommez vos fichiers `spk001_p0000.wav`, `spk001_p0001.wav`, etc. : le
pipeline s'appuie sur ce format pour rattacher chaque audio à sa phrase.

## 4. Après la session

```bash
# 1. vérifier que tout a bien été enregistré
python -m darija_tts.cli validate-session --speaker spk001

# 2. intégrer au dataset (détection du texte par sidecar ou ASR)
python -m darija_tts.cli ingest --src data/incoming/spk001 --speaker spk001

# 3. pipeline complet
python run_pipeline.py --root data
```

## 5. Points de vigilance

- **Ne lisez pas de chiffres** : les prompts contiennent déjà la forme écrite.
- **N'accentuez pas** : lisez comme vous parlez, pas comme on lit un livre.
- **Gardez votre accent et votre rythme** : c'est justement ce qu'on veut
  modéliser. Ne « corrigez » pas votre darija.
- Si une phrase contient du français ou de l'anglais, lisez-le tel quel :
  le code-switching fait partie de la parole marocaine.
- Une session complète dure 45 min : c'est mieux que 10 sessions de 5 min.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data")
    ap.add_argument("--config")
    ap.add_argument("--speakers", type=int, default=15, help="nombre de locuteurs à pré-enregistrer")
    ap.add_argument("--prompts-per-speaker", type=int, default=200)
    ap.add_argument("--regions", default=",".join(REGIONS))
    args = ap.parse_args()

    cfg = load_config(args.config, args.root)
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]

    rec_dir = ensure_dir(cfg.path("raw_recordings"))
    incoming = ensure_dir(cfg.root / "incoming")
    processed = ensure_dir(cfg.path("processed"))
    ensure_dir(cfg.path("reports"))
    ensure_dir(cfg.path("splits_dir"))

    pool_path = cfg.config_dir.parent / "resources" / "seed_prompts.csv"
    prompts = load_prompt_pool(pool_path) if pool_path.exists() else []

    created = []
    for i in range(1, args.speakers + 1):
        spk = f"spk{i:03d}"
        region = regions[(i - 1) % len(regions)] if regions else "unknown"
        ensure_dir(rec_dir / spk)

        build_speaker_card(
            spk,
            {
                "language": "ary",
                "dialect_region": region,
                "consent_status": "pending",
                "consent_reference": f"CONSENT-{spk.upper()}",
                "can_publish": "no",
                "can_commercialize": "no",
                "speech_style": "read_speech",
                "recording_environment": "unknown",
            },
            processed,
        )
        if prompts:
            build_prompt_sheet(spk, prompts, rec_dir, n_prompts=args.prompts_per_speaker)
        render_consent(
            spk,
            f"CONSENT-{spk.upper()}",
            scope="recherche et développement TTS (dataset darija)",
            can_publish="non (corpus interne, publication à négocier)",
            can_commercialize="non",
            out_dir=rec_dir / spk,
        )
        created.append(spk)

    manifest_tpl = build_manifest_template(rec_dir, MANIFEST_COLUMNS)
    instructions = rec_dir / "INSTRUCTIONS_ENREGISTREMENT.md"
    instructions.write_text(INSTRUCTIONS, encoding="utf-8")

    # registre de validation des licences (vide)
    from darija_tts.collect.licenses import load_verifications, save_verifications

    data = load_verifications(cfg.config_dir)
    save_verifications(cfg.config_dir, data)

    print(f"Dataset prêt dans {cfg.root}")
    print(f"  locuteurs pré-enregistrés : {len(created)} ({', '.join(created[:5])}…)")
    print(f"  fiches de lecture         : {rec_dir}/prompts_<speaker>.csv")
    print(f"  consentements             : {rec_dir}/<speaker>/consent_<speaker>_fr.md")
    print(f"  modèle de manifeste       : {manifest_tpl}")
    print(f"  instructions              : {instructions}")
    print(f"  dossier d'intake          : {incoming}   <- déposez vos enregistrements ici")
    print()
    print("Prochaines étapes :")
    print("  1. faire signer les consentements, remplir les fiches de locuteur")
    print("  2. enregistrer, puis déposer les fichiers dans data/incoming/<speaker>/")
    print("  3. python -m darija_tts.cli ingest --src data/incoming --asr-backend faster-whisper")
    print("  4. python run_pipeline.py --root data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
