# Dictionnaire des métadonnées

Source de vérité : `src/darija_tts/schema.py`.

---

## 1. `processed/metadata.csv` — une ligne par utterance

### Identité et texte

| Champ | Type | Description |
|---|---|---|
| `id` | str | identifiant unique (`<source>_<split>_<index>` ou `spk001_0001`) |
| `text_original` | str | texte brut, **non modifié** |
| `text_normalized` | str | forme canonique en alphabet arabe |
| `text_tts` | str | forme finale pour le TTS (nombres/symboles dépliés) |
| `text_arabizi` | str | forme latine (fournie ou générée) |
| `text_key` | str | SHA-1 du texte arabe plié |
| `text_key_roman` | str | SHA-1 du texte latin plié |
| `script` | enum | `arabic` / `latin` / `mixed` / `none` |
| `norm_confidence` | float | confiance de la conversion Arabizi→Arabe (0-1) |

### Audio

| Champ | Type | Description |
|---|---|---|
| `audio_path` | str | chemin relatif (POSIX) vers `processed/audio/...` |
| `audio_path_local` | str | chemin du fichier brut (traçabilité) |
| `speaker_id` | str | identifiant du locuteur (vide si inconnu) |
| `duration` | float | durée en secondes |
| `sample_rate` | int | fréquence d'échantillonnage du fichier traité |
| `channels` | int | nombre de canaux (1) |
| `num_samples` | int | nombre d'échantillons |

### Provenance et licence

| Champ | Type | Description |
|---|---|---|
| `language` | str | `ary` (darija), `ar`, `fr`, `zgh`, `mul` |
| `dialect` | str | `moroccan_darija`, … |
| `dialect_region` | str | région/variété (casablanca, rabat, … ou `unknown`) |
| `source` | str | identifiant de la source (`recording`, `doda_audio`, `wiki_ary`…) |
| `source_detail` | str | détail (fichier, split, sous-ensemble) |
| `source_url` | str | URL exacte de la source |
| `data_type` | enum | `human_recording` / `public_dataset` / `web_speech` / `web_text` / `synthetic_tts` |
| `is_synthetic` | bool | `true` si généré par TTS |
| `license` | str | `consented`, `CC-BY-4.0`, `CC-BY-SA-4.0`, `CC-BY-NC-*`, `research_only`, `unknown`… |
| `license_url` | str | URL de la licence |
| `license_verified` | bool | licence vérifiée manuellement |
| `attribution_required` | bool | attribution obligatoire |
| `attribution_text` | str | mention d'attribution à reproduire |

### Qualité et alignement

| Champ | Type | Description |
|---|---|---|
| `audio_quality` | enum | `excellent` / `good` / `fair` / `poor` / `no_audio` |
| `audio_quality_score` | float | 0-100 |
| `audio_quality_flags` | str | contrôles en échec (`;`-séparés) |
| `transcription_quality` | enum | `human_read` / `asr_verified` / `asr_unverified` / `asr_suspect` / `failed` / `unknown` |
| `transcription_source` | str | origine de la transcription (humain, `asr:faster-whisper:large-v3`…) |
| `asr_transcript` | str | transcription automatique brute |
| `align_score` | float | score d'alignement 0-1 |
| `align_flags` | str | anomalies d'alignement |

### Annotations linguistiques

| Champ | Type | Description |
|---|---|---|
| `sentence_type` | str | `question`, `statement`, `negation`, `command`, `exclamation` (combinés par `|`) |
| `style` / `speech_style` | str | registre (`read_speech`, `conversational`, `dialogue`…) |
| `formality` | enum | `formal` / `neutral` / `informal` / `unknown` |
| `has_number` | bool | contient un nombre |
| `has_date` | bool | contient une date ou une heure |
| `has_proper_noun` | bool | contient un nom propre |
| `is_code_switched` | bool | mélange arabe / latin |
| `num_tokens` | int | nombre de jetons |

### Workflow

| Champ | Type | Description |
|---|---|---|
| `split` | enum | `train` / `validation` / `test` |
| `review_status` | enum | `pending` / `accepted` / `rejected` / `fixed` / `dropped_duplicate` |
| `review_flags` | str | anomalies à traiter |
| `notes` | str | remarques libres |

---

## 2. `processed/speakers.csv` — une ligne par locuteur

| Champ | Description |
|---|---|
| `speaker_id` | identifiant pseudonymisé (jamais le nom) |
| `gender` | `male` / `female` / `child` / `unspecified` |
| `age_range` | tranche (`25-34`) |
| `dialect_region` | région d'origine / variété de darija |
| `language` | `ary` par défaut |
| `voice_type` | timbre dominant |
| `speech_style` | style de parole dominant |
| `recording_environment` | `studio` / `home_quiet` / `home_noisy` / `office` / `field` / `mobile` / `unknown` |
| `microphone` | `lavalier` / `dynamic` / `condenser` / `usb` / `headset` / `smartphone` / `unknown` |
| `sample_rate` | fréquence d'enregistrement |
| `consent_status` | `signed` / `pending` / `withdrawn` / `unknown` |
| `consent_reference` | référence du formulaire signé |
| `consent_date` | date de signature |
| `consent_scope` | périmètre d'usage accordé |
| `can_publish` | diffusion publique du corpus autorisée ? |
| `can_commercialize` | usage commercial autorisé ? |
| `anonymize` | anonymisation exigée ? |
| `num_utterances` | nombre d'utterances retenues |
| `total_duration` | durée totale (s) |
| `notes` | remarques |

---

## 3. Fichiers de rapports

| Fichier | Contenu |
|---|---|
| `reports/dataset_statistics.csv` | format long : `dimension, category, count, percent` |
| `reports/diversity_report.json` | métriques de diversité (scalaires) |
| `reports/per_speaker_stats.json` | profil par locuteur |
| `reports/quality_report.csv` | un contrôle par ligne |
| `reports/duplicates.csv` | groupes de doublons + décision |
| `reports/filtered_out.csv` | échantillons retirés + motif |
| `reports/leakage_report.json` | recouvrement locuteurs / textes / audios entre splits |
| `reports/review_queue.csv` | file de revue humaine |

---

## 4. Contrôle de cohérence recommandé

```python
import pandas as pd
df = pd.read_csv("data/processed/metadata.csv")

# unicité
assert df["id"].is_unique
# cohérence licence / source
assert (df[df["data_type"] != "human_recording"]["license"] != "unknown").all()
# pas de locuteur sans consentement
assert (df[df["speaker_id"].notna()]["review_status"] != "pending").all()
# cohérence durée / fichier
assert (df["duration"] > 0).all()
# un seul split par échantillon
assert df["split"].dropna().isin({"train", "validation", "test"}).all()
```
