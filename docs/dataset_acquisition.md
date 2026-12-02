# Acquisition du dataset — enregistrements humains et vérification des licences

Ce document décrit les deux chantiers ouverts au projet :
**A. l'acquisition d'enregistrements vocaux humains réels**, et
**B. la vérification des licences des sources externes**.
Le reste du pipeline est déjà automatisé et validé.

---

# A. Acquisition d'enregistrements humains réels

## A.1 Le pipeline est prêt à recevoir vos fichiers

Tout ce qui doit exister avant l'enregistrement a été créé :

```bash
python scripts/prepare_dataset.py --root data --speakers 15
```

Cette commande crée :

| Élément | Emplacement | Rôle |
|---|---|---|
| 15 fiches de locuteur pré-enregistrées | `data/processed/speakers.csv` | `consent_status = pending` → à passer à `signed` après signature |
| 15 fiches de lecture | `data/raw/recordings/prompts_spkXXX.csv` | 115 phrases équilibrées (questions, négations, nombres, noms propres, professionnel, formel, dialogue, long) |
| 30 formulaires de consentement | `data/raw/recordings/spkXXX/consent_spkXXX_{fr,ar}.md` | bilingue FR + darija, à signer |
| Modèle de manifeste | `data/raw/recordings/manifest_template.csv` | à remplir si ingestion manuelle |
| Instructions d'équipe | `data/raw/recordings/INSTRUCTIONS_ENREGISTREMENT.md` | protocole complet, en français |
| Dossier d'intake | `data/incoming/` | **déposez vos enregistrements ici** |

> La banque de prompts contient 115 phrases. Pour viser 200-300 phrases par
> locuteur, il faut enrichir `resources/seed_prompts.csv` (le pipeline
> signale explicitement l'épuisement de la banque).

## A.2 Comment déposer vos fichiers

Trois organisation possibles, **reconnues automatiquement** :

```
data/incoming/
├── spk001/            ← (1) un dossier par locuteur (recommandé)
│   ├── spk001_p0000.wav
│   ├── spk001_p0001.wav
│   └── ...
├── spk002/ ...
└── spk_flat_0001.wav ← (2) fichiers à plat, préfixe de locuteur dans le nom
```

## A.3 Comment le texte est retrouvé

Par ordre de priorité :

1. **sidecar** `<nom>.txt` (une ligne) ou `<nom>.json`
   (champs `text`, `transcription`, `sentence`, `content`, `label`) ;
2. **table de correspondance** `texts.csv` dans le dossier du locuteur,
   colonnes `stem`/`file`/`id` + `text` ;
3. **transcription ASR** automatique (`faster-whisper` ou `transformers`) ;
4. sinon : l'échantillon est marqué « sans texte » et part en revue humaine.

## A.4 La commande d'ingestion

```bash
python -m darija_tts.cli ingest --src data/incoming --root data
# variantes utiles :
python -m darija_tts.cli ingest --src data/incoming/spk001 --speaker spk001 --root data
python -m darija_tts.cli ingest --src data/incoming --asr-backend faster-whisper --root data
python -m darija_tts.cli ingest --src data/incoming --no-asr --root data
```

La commande :

* copie les fichiers dans `data/raw/recordings/<speaker>/` ;
* **inspecte chaque fichier** (durée, fréquence, canaux, niveau, clipping,
  silence, SNR) et signale immédiatement les fichiers corrompus ;
* calcule le MD5 (déduplication future) ;
* écrit `data/raw/recordings/manifest.csv` avec le texte, le locuteur, la
  provenance, la licence et le statut de consentement ;
* est **idempotente** (rejouer la commande ne duplique rien) ;
* utilise des identifiants **stables** (hash du chemin), donc indépendants de
  l'ordre d'exécution.

Exemple de sortie :

```json
{
  "n_files": 21, "n_with_text": 9, "n_without_text": 12,
  "n_errors": 1, "n_speakers": 5,
  "files_per_speaker": {"spk001": 4, "spk002": 4, "spk003": 4,
                        "spk_tab": 4, "spk-flat": 5}
}
```

## A.5 Après l'ingestion

```bash
python run_pipeline.py --root data          # tout le pipeline
python -m darija_tts.cli reports --root data # diversité + file de revue
```

Et **impérativement**, signer les consentements avant l'export :

```bash
python -m darija_tts.cli add-speaker --speaker spk001 \
       --gender female --age-range 25-34 --region casablanca \
       --environment studio --microphone lavalier \
       --consent-status signed --consent-ref CONSENT-SPK001 --root data
```

L'export bloque automatiquement toute parole humaine dont le consentement
n'est pas `signed` (`reports/consent_blocked.csv`).

## A.6 Vérifier une session avant de l'intégrer

```bash
python -m darija_tts.cli validate-session --speaker spk001 --root data
```

Renvoie le taux de complétion, les prompts manquants et les fichiers hors
plage de durée.

## A.7 Points de vigilance avant de donner les fichiers

1. **Les consentements d'abord.** Sans signature, les enregistrements ne sont
   pas exportables (blocage automatique, pas seulement recommandé).
2. **Ne pas renommer le format** : WAV/FLAC/MP3 sont tous acceptés, mais le
   WAV non compressé évite une conversion.
3. **Un seul locuteur par dossier** (ou un préfixe de locuteur dans le nom) :
   sinon les voix sont mélangées et le split par locuteur devient faux.
4. **Garder les fichiers que le locuteur a ratés** : le pipeline les signale
   (qualité, durée) et la revue humaine tranche. Ne pas les supprimer
   silencieusement — la traçabilité compte.
5. **Les phrases longues (> 20 s)** seront signalées : les découper ou les
   refaire.

---

# B. Vérification des licences

## B.1 Deux niveaux, volontairement séparés

| Niveau | Outil | Effet |
|---|---|---|
| **Contrôle automatique** | `verify-licenses` | va chercher la licence par API officielle et sur la page ; signale les écarts ; **n'autorise rien** |
| **Validation humaine** | `record-license` / édition de `configs/licenses_verified.yaml` | c'est ce qui débloque l'export |

## B.2 Ce que fait le contrôle automatique

* **API Hugging Face** (`api/datasets/<id>`) : licence déclarée dans la carte,
  et surtout l'indicateur **`gated`** (accès conditionnel : compte +
  acceptation des conditions).
* **API Zenodo** : `metadata.license.id`.
* **API GitHub** : `license.spdx_id`.
* **Page web** : recherche de mentions de licence, avec résolution des
  variantes (`cc-by-sa-4.0` ≡ `CC BY-SA 4.0` ≡ `CC BY-SA 4.0`).

Statuts possibles : `match`, `mismatch`, `ambiguous`, `not_found`.

> `ambiguous` = plusieurs licences contradictoires trouvées (cas réel : la
> fiche indique CC BY 4.0, la page indique CC BY-SA 4.0). On ne tranche pas
> tout seul : un humain arbitre.

## B.3 Résultat du contrôle du 2026-11-15

| Source | Statut | Licence déclarée | Licence API | Accès |
|---|---|---|---|---|
| `doda_audio` (AtlasIA DODa) | match | MIT | `mit` | **gated** |
| `wiki_darija_audio` | **ambiguous** | CC-BY-SA-4.0 | `cc-by-4.0` | **gated** |
| `wiki_darija_audio_segmented` | mismatch | unknown | — | ouvert |
| `dvoice` | not_found | unknown | — | manuel |
| `casablanca` | match | CC-BY-NC-ND-4.0 | `cc-by-nc-nd-4.0` | ouvert |
| `mdc_moroccan_asr` | **ambiguous** | CC-BY-NC-SA-4.0 | — | inscription |
| `common_voice_ary` | not_found | CC0-1.0 | — | manuel |
| `massive_ar_ma` | not_found | CC-BY-4.0 | — | manuel |
| `morpheme` | not_found | unknown | — | manuel |
| `mder_ma` | match | CC-BY-4.0 | — | manuel |
| `mdvc` | match | CC-BY-4.0 | `cc-by-4.0` | ouvert |
| `wiki_ary` | **ambiguous** | CC-BY-SA-4.0 | — | ouvert |
| `goud_ma`, `fw_darija`, `atlaset`, `mac_corpus`, `msmd_darija` | not_found | to_verify | — | **gated** pour 2 |

### Ce que ce contrôle a corrigé

* **`doda_audio` n'est pas CC-BY-SA mais MIT** (lu sur l'API officielle) ;
  le registre a été corrigé.
* **4 datasets sont « gated »** : un compte Hugging Face et l'acceptation des
  conditions sont obligatoires avant tout téléchargement. C'est un point
  bloquant à anticiper.
* **`casablanca` est bien CC-BY-NC-ND** (non commercial, sans dérivé) :
  il reste **exclu** d'un livrable commercial ou d'un export destiné à
  l'entraînement public.
* Le dépôt GitHub historique de MASSIVE n'est plus accessible : la licence
  CC-BY-4.0 doit être confirmée sur la page officielle de distribution.

## B.4 La commande

```bash
# contrôle automatique de toutes les sources
python -m darija_tts.cli verify-licenses --root data
python scripts/show_license_report.py

# validation humaine d'une source
python -m darija_tts.cli record-license --source doda_audio \
       --status confirmed --license MIT \
       --license-url "https://huggingface.co/datasets/atlasia/DODa-audio-dataset" \
       --verified-by "Nom Prénom" \
       --note "licence lue sur la carte du dataset, le dataset est gated" \
       --root data

# état de la validation
python -m darija_tts.cli licenses-status --root data
```

## B.5 Le registre qui fait foi

`configs/licenses_verified.yaml` :

```yaml
verifications:
  doda_audio:
    status: confirmed        # confirmed | rejected | pending
    license: MIT
    license_url: https://huggingface.co/datasets/atlasia/DODa-audio-dataset
    verified_by: Nom Prénom
    verified_at: 2026-11-15T02:30:00+00:00
    note: ...
    evidence: reports/license_evidence/doda_audio.json
    auto_check: match
    auto_detected: mit
```

## B.6 Effet sur l'export

`export.require_verified_license` (actif par défaut) : toute source externe
dont le statut n'est pas `confirmed` est **exclue** de l'export final et
listée dans `reports/license_blocked.csv`.

Les enregistrements internes (`licence = consented`) et les données
synthétiques (licence propre) ne sont pas concernés : ils sont couverts par
le consentement individuel et par leur licence respectively.

## B.7 Ce qui reste à faire, source par source

| Priorité | Source | Action |
|---|---|---|
| 1 | `doda_audio` | créer un compte HF, accepter les conditions, puis valider MIT |
| 1 | `common_voice_ary` | confirmer CC0 sur la fiche de téléchargement, puis valider |
| 2 | `wiki_darija_audio` | arbitrer CC BY 4.0 (API) vs CC BY-SA 4.0 (page) |
| 2 | `wiki_ary` | confirmer que seule la licence BY-SA s'applique au texte |
| 2 | `mdc_moroccan_asr` | lire les CGU (non commercial ? redistribution ?) |
| 3 | `massive_ar_ma`, `mder_ma`, `morpheme`, `dvoice`, `mac_corpus`, `goud_ma` | vérifier manuellement |
| — | `casablanca` | **exclu** du périmètre (NC-ND) |

---

# C. Récapitulatif : que faire maintenant

```bash
# 1. préparer la campagne (déjà fait, mais reproductible)
python scripts/prepare_dataset.py --root data --speakers 15

# 2. faire enregistrer, déposer les fichiers dans data/incoming/

# 3. ingérer
python -m darija_tts.cli ingest --src data/incoming --root data

# 4. signer les consentements (obligatoire pour l'export)
python -m darija_tts.cli add-speaker --speaker spk001 --consent-status signed \
       --consent-ref CONSENT-SPK001 --root data

# 5. vérifier les licences publiques
python -m darija_tts.cli verify-licenses --root data
python -m darija_tts.cli record-license --source doda_audio --status confirmed \
       --license MIT --verified-by "..." --root data

# 6. pipeline complet
python run_pipeline.py --root data
```

Le point 4 et le point 5 sont les deux verrous : sans consentement signé et
sans licence validée, l'export reste volontairement vide.
