# Rapport détaillé du projet : laboratoire TTS darija marocain

**Projet :** Moroccan Darija TTS Lab
**Dossier :** `<projet>`
**Date du rapport :** 6 décembre 2026
**Machine :** Windows 11 Home 10.0.26300 · Intel Core i5-1135G7 (4 cœurs / 8 fils) · 7,8 Go de RAM · CPU uniquement (pas de GPU)

---

## Sommaire

1. Vue d'ensemble
2. Structure du dépôt et des dossiers
3. Environnements Python et versions
4. Étape 1 — Remplacement des données par le dépôt GitHub
5. Étape 2 — Maintenance du laboratoire (référence Habibi, script d'évaluation, audit de sauvegarde)
6. Étape 3 — Audit des modèles, environnements et caches
7. Étape 4 — Interface web de test (GUI)
8. Étape 5 — Corpus de phase 1 : construction, contrôle qualité, partitions
9. Étape 6 — Sources, licences et statut juridique
10. Étape 7 — Intégration des cinq familles de modèles
11. Étape 8 — Benchmark CPU (temps, RAM)
12. Étape 9 — Tests logiciels
13. Étape 10 — Article scientifique (paper/)
14. Étape 11 — Audit scientifique et corrections
15. Étape 12 — Git, GitHub et Pull Request
16. Limites et risques
17. Problèmes ouverts et prochaines actions
18. Annexe A — Chemins des fichiers importants
19. Annexe B — Commandes utiles
20. Annexe C — Glossaire

---

## 1. Vue d'ensemble

Le projet est un **laboratoire de recherche local** pour la synthèse vocale (TTS) du **darija marocain**, conçu pour tourner sur un PC Windows sans GPU. Il réunit :

- un **pipeline de préparation des données** (téléchargement, normalisation audio 16 kHz mono, contrôle qualité, dédoublonnage, partitions par locuteur, traçabilité des licences) ;
- une **interface web principale** (`tools/tts_test_gui.py`, port 7860) qui permet de tester quatre familles de modèles TTS sur les mêmes phrases ; l'interface de démonstration de SpeechT5 est développée séparément (voir section 7)
- un **protocole de mesure** du temps d'inférence (RTF, latence) et de la mémoire vive pic, sur CPU ;
- un **article scientifique** en français (format ACM `sigconf`, pdfLaTeX, prêt pour Overleaf) qui décrit ce laboratoire.

**Ce que le projet établit :** le coût d'inférence des modèles sur CPU, la traçabilité des données et des licences, et la reproductibilité des mesures.

**Ce que le projet n'établit pas :** la qualité de la voix. Aucun WER, CER ni MOS n'a été mesuré. Aucun modèle n'est classé par qualité sonore.

### État actuel en une page

| Domaine | État |
|---|---|
| Données phase 1 | 4 297 clips retenus (4,301 h), 2 sources ; partitions seulement pour Tachelhiyt-Darija |
| Données GitHub (v1/v2) | Copiées dans `data/processed/`, distinctes du corpus de phase 1 |
| Modèles intégrés | 5 familles, 7 configurations exécutables |
| Benchmark | 21 générations (12 du protocole Windows actuel, 9 SpeechT5 historiques), 0 erreur |
| Tests | 43 tests unitaires, 43 réussis |
| Article | Rédigé en français, **non compilé** (aucun moteur LaTeX local) |
| Git | Branche `local-update` avec commit `2abba7f`, **non poussée**, aucune PR |
| Sauvegarde | `_backup_old_tts_darija_data_2026-12-05`, 10,37 Go, intacte |

---

## 2. Structure du dépôt et des dossiers

### 2.1 Dossier du projet (`<projet>`)

| Dossier | Contenu | Taille |
|---|---|---|
| `tools/` | Interface web (`tts_test_gui.py`) et wrapper Model A (`model_a_synthesize.py`) | faible |
| `scripts/` | Pipeline de données, audits de locuteurs, partitions, builds, benchmark, évaluation | faible |
| `tests/` | 8 fichiers de tests pytest | faible |
| `configs/` | `phase1.json`, `scratch.json`, `speaker_discovery.json` | faible |
| `colab/` | Notebook d'affinage MMS, `checkpointing.py`, `prepare_colab_dataset.py`, `patch_upstream.py` | faible |
| `data/` | `habibi_ref/` (1 clip de référence Habibi) et `processed/` (données GitHub v1/v2) | 14 Mo |
| `models/` | Poids des modèles (MMS, DarijaTTS, Habibi, Model A, SpeechT5, ECAPA) | **5 353 Mo** |
| `reports/` | Statistiques, manifestes de téléchargement, phrases de l'interface, exemples audio de test | 8 Mo |
| `outputs/` | Journal d'exécution et audit de licences | faible |
| `paper/` | Article, figures, bibliographie, données du benchmark, rapports d'audit | faible |

Le dossier `models/` pèse à lui seul plus de 5 Go. Il est exclu de Git.

### 2.2 Dossiers hors du projet (même racine que le projet)

| Chemin | Rôle |
|---|---|
| `<racine>\_backup_old_tts_darija_data_2026-12-05` | Sauvegarde datée, 10,37 Go, 86 712 fichiers, **ne doit pas être modifiée ni supprimée** |
| `<racine>\envs\` | Environnements Python (dont `darijatts`) |
| — | Cache pip supprimé le 6 décembre 2026 (cache régénérable, non publié) |
| `%USERPROFILE%\envs\coqui` | Environnement Coqui pour Model A (indiqué dans le README) |

### 2.3 Dépôt GitHub de référence

- Dépôt : `https://github.com/DonHaytam/Darija-TTS`
- Branche `master` (défaut) : après la synchronisation du 6 décembre 2026, elle contient le laboratoire courant (README, rapport, licences, configurations, tests). L'ancien pipeline de données a été retiré de l'arbre ; son historique reste accessible (commit `8256ea0` et antérieurs).
- Branche `habibi-interface` : interface de test et poids Habibi (Git LFS). Non fusionnée dans `master`.
- Branches `fix/main-stabilization` et `local-update` : fusionnées dans `master` par les pull requests #2 et #1. `training-evaluation` : non modifiée.
- Branche de synchronisation : `sync/lab-final-2026-12-06`, source de la pull request vers `master`.

---

## 3. Environnements Python et versions

Le projet utilise plusieurs environnements isolés, car les modèles n'ont pas les mêmes dépendances.

| Environnement | Python | Bibliothèques principales | Usage |
|---|---|---|---|
| Principal (`python`) | 3.10.0 | torch 2.12.0, transformers 4.45.2, soundfile 0.14.0, numpy 2.2.6, psutil 7.2.2, pytest, matplotlib | Interface, tests, benchmark MMS, SpeechT5, figures |
| `darijatts` | 3.10 | torch 2.12.0, transformers 4.46.3, outetts 0.3.3, numpy 2.2.6 (pas de psutil) | DarijaTTS 500M, SpeechT5 |
| `habibi` | 3.10 | torch 2.8.0, transformers 5.20.2, numpy 1.26.4, habibi-tts 0.1.3, psutil 7.2.2 | Habibi-TTS MAR |
| `coqui` | 3.10 | coqui-tts 0.27.3, transformers 4.45.2, torch 2.4.1+cpu | Model A (VITS) |

**Pourquoi c'est important :** les écarts de versions de `transformers` et de `torch` rendent les mesures de temps non strictement comparables entre modèles. Cette limite est documentée dans l'article (section 4.3 et 7.2).

---

## 4. Étape 1 — Remplacement des données par le dépôt GitHub

**Objectif de l'utilisateur :** remplacer les données locales par celles du dépôt `DonHaytam/Darija-TTS`, dossier `data/processed`.

**Actions réalisées :**

1. Téléchargement du dossier `data/processed` du dépôt (10 fichiers) dans une copie de travail.
2. Vérification des fichiers par hachage des blobs Git : les 10 fichiers sont identiques au dépôt.
3. Copie dans `<projet>\data\processed\`.
4. Problème rencontré : une commande `mv` a échoué (« Permission denied »), et le script a continué avec `cp`. Résultat : 10 fichiers fusionnés dans l'ancien dossier, sans écrasement (le nombre de fichiers a augmenté de exactement 10). Les copies fusionnées sont restées dans la sauvegarde, qui ne doit pas être modifiée.

**Contenu obtenu (`data/processed/`) :**

| Fichier | Lignes (fichier brut) | Description |
|---|---|---|
| `metadata.csv` | 5 474 | Métadonnées globales |
| `speakers.csv` | — | Identifiants de locuteurs |
| `text_corpus/darija_text.csv` | — | Corpus textuel |
| `tts_final/dataset.csv` / `.jsonl` / `licenses_manifest.csv` | 175 (lignes brutes) | Export TTS v1 (le nombre de lignes brutes ne correspond pas au nombre d'enregistrements, car les champs peuvent contenir des retours à la ligne) |
| `tts_final_v2/dataset.csv` / `.jsonl` / `NOTICE.md` / `licenses_manifest.csv` | 4 746 (lignes brutes) | Export TTS v2 |

**Ce que le dépôt GitHub déclare (README distant) :**
- v1.0.0 : 4 745 énoncés, ~3,21 h, 4 597 DODa (7 locuteurs) + 148 dvoice.
- v2.0.0 : 43 722 énoncés, 35,0254 h, 4 sources (DODa, DVoice, anassdabaghi, KandirResearch) ; le statut juridique est en conflit ou non résolu pour une partie importante.

**Point de vigilance :** ces données (v1/v2) **ne sont pas** le corpus de phase 1 de l'article (4 297 clips). Ce dernier se trouve dans la sauvegarde, sous `old_data\final_darija_tts\metadata\metadata.csv`.

---

## 5. Étape 2 — Maintenance du laboratoire

Cette étape regroupe trois tâches : la référence audio Habibi, le script d'évaluation, et l'audit de la sauvegarde.

### 5.1 Référence audio Habibi

- L'interface pointait vers un chemin `scratch_tier_v2` qui n'existait plus.
- Correction : une copie du clip `anass_tts_darija-darija-000089.wav` a été placée dans `data/habibi_ref/`.
- Empreinte SHA-256 de la copie : `6CF9461C16E1A6A0239AE39F00C6A8FA8FD5EA153FDD9CFA16281A387267EF46`.
- Ce dossier est exclu de Git (`.gitignore`).
- `tools/tts_test_gui.py`, ligne 147 : `HABIBI_REF = ROOT / "data" / "habibi_ref" / "anass_tts_darija-darija-000089.wav"`.

### 5.2 Script d'évaluation `scripts/eval_tts_speed.py`

Modifications :
- Argument `--data` obligatoire (chemin du fichier `test.csv`).
- Erreur explicite (code de sortie 1) si le fichier de métadonnées est absent.
- Erreur si le nombre de lignes `mms_ok` est inférieur à `--n`.
- Docstring mise à jour.

### 5.3 Audit de la sauvegarde

- Sauvegarde : `<racine>\_backup_old_tts_darija_data_2026-12-05`, 10,37 Go, 86 712 fichiers.
- Action : hachage SHA-256 de tous les fichiers, en lecture seule. **Aucun fichier n'a été supprimé ni modifié.**
- Le fichier `test.csv` d'origine de l'évaluation (`old_data\final_darija_tts_v4\metadata\test.csv`) n'a pas été touché.

---

## 6. Étape 3 — Audit des modèles, environnements et caches

Audit en lecture seule des dossiers `models/`, `envs/`, `pip_cache/` et `reports/`.

- Les doublons ont été repérés par empreinte SHA-256. **Aucun doublon n'a été supprimé.**
- Le journal d'audit est dans `outputs/reports/execution_log.md`.

| Dossier | Taille | Remarque |
|---|---|---|
| `models/darija-500m` | 2 254 Mo | DarijaTTS 500M (safetensors et pytorch_model.bin, doublon possible) |
| `models/habibi-mar` | 1 287 Mo | Poids Habibi-TTS MAR |
| `models/model-a-vits-scratch` | 990 Mo | Checkpoint 6000 du modèle A |
| `models/speecht5-darija` | 600 Mo | SpeechT5 affiné (`model.safetensors`, `voices.npz`, `hifigan/`) |
| `models/mms-tts-ara` | 139 Mo | MMS-ara |
| `models/spkrec-ecapa-voxceleb` | 86 Mo | Modèle d'empreintes vocales (non utilisé pour la synthèse) |

**Décision :** aucune suppression sans accord explicite. Les doublons éventuels sont signalés, pas supprimés.

---

## 7. Étape 4 — Interface web de test (GUI)

**Fichier :** `tools/tts_test_gui.py` (serveur HTTP de la bibliothèque standard, une seule page).

**Lancement** (depuis `<projet>`) :

```
<racine>\envs\darijatts\Scripts\python.exe tools\tts_test_gui.py
```

Puis ouvrir `http://127.0.0.1:7860`.

**Fonctionnement :**
- Un menu unique liste les modèles. La fonction `synthesize(texte, nom)` dispatche vers le modèle choisi.
- Chaque appel renvoie `{wav, latency_s, audio_s, rtf, chars, dropped}`.
- Limite affichée : 300 caractères par requête.
- Les modèles en sous-processus (Model A, Habibi) rechargent leurs poids à chaque requête.

**Modifications réalisées :**
- Menu des phrases : `reports/gui_sentences.csv` remplace `reports/eval_v4/model_c_zero_shot/sentences.csv`. Ce dernier contenait de l'arabe doublement encodé (mojibake) et n'a pas été modifié.
- Vérification : serveur démarré, réponse HTTP 200, titre « Darija TTS - zero-shot test ».

**Entrées du menu non installées :** « Habibi-TTS DODA » et « Golha Darija » (modèles de 6 Go et ~2 Go non téléchargés) : l'interface affiche un message de refus.

**SpeechT5 : trois éléments distincts**

1. **Interface principale du projet**, présente dans le dépôt : `tools/tts_test_gui.py`, décrite ci-dessus. Elle ne contient plus d'entrée SpeechT5.
2. **Interface SpeechT5**, développée séparément par un membre du groupe. Elle n'est pas présente dans le dossier local du projet. Son code est dans la branche `app` du dépôt GitHub (commit `9262563`, vérifié à distance) : application Flask `app/app.py`, template HTML, README et `requirements.txt`. Le code a été lu sans être exécuté. La branche ne contient ni poids, ni capture d'écran, ni fichier audio. Dans cette application, le paramètre de voix est ignoré et la voix `voix_6` est imposée.
3. **Démonstration de cette interface** prévue devant le professeur lors de la présentation du projet.

### 7.1 Limites de l'interface

- Model A n'accepte pas l'alphabet latin : l'interface refuse l'entrée avec un message.
- Model A : les lettres latines sont ignorées silencieusement.
- SpeechT5 et Model A produisent un bruit de fond faible avant ou après certaines phrases (mesuré, non corrigé). **Écouter avant utilisation.**
- Habibi peut planter (violation d'accès) si la RAM libre est inférieure à environ 3 Go.

---

## 8. Étape 5 — Corpus de phase 1 : construction, contrôle qualité, partitions

Corpus de l'article, lu dans la sauvegarde (`old_data\final_darija_tts\metadata\metadata.csv`, lecture seule).

### 8.1 Statistiques finales (lignes au statut `pass`)

| Source | Clips | Heures | Locuteurs | Partitions |
|---|---:|---:|---:|---|
| DVOICE Darija v1.1 | 2 951 | 3,298 | 0 (pas de champ) | `unassigned` (aucune partition) |
| Tachelhiyt-Darija, côté darija | 1 346 | 1,003 | 25 | train 1 076 · validation 131 · test 139 |
| **Total** | **4 297** | **4,301** | 25 | — |

Heures par partition (Tachelhiyt) : 0,808 h · 0,103 h · 0,091 h (somme 1,002 h, arrondi).

Vérifications :
- Aucun locuteur n'apparaît dans deux partitions.
- Toutes les lignes sont à 16 000 Hz.
- Licences : DVOICE `CC-BY-4.0` (statut `LICENSE_VERIFIED`, déclaration du dépôt) ; Tachelhiyt `MIT` (statut `LICENSE_UNCLEAR`).

### 8.2 Contrôle qualité

| Motif | Source | Nombre | Effet |
|---|---|---:|---|
| `duplicate_audio_of` | DVOICE | 24 | rejeté |
| `placeholder_transcript` | Tachelhiyt | 1 | rejeté |
| `clipping` | Tachelhiyt | 39 | signalé (conservé hors partitions) |
| `no_letters` | DVOICE | 16 | signalé (conservé hors partitions) |

Total : 25 rejetés, 55 signalés. Les signalés ne sont pas dans les métadonnées finales.

### 8.3 Côté tachelhiyt (zgh), non utilisé

Dans `reports/dataset_stats.md`, une ligne « Tachelhiyt side » indique 1 386 lignes, dont 1 127 retenues, 78 signalées et 181 rejetées. Cette ligne **ne fait pas partie du corpus de l'article**. Elle a été écartée.

### 8.4 Écart entre rapports

| Rapport | Valeur | Explication |
|---|---|---|
| `dataset_stats.md` : train/validation/test du côté darija | 1 106 / 135 / 144 | Inclut les 39 clips signalés (1 385 = 1 346 + 39) |
| Métadonnées finales | 1 076 / 131 / 139 | Seuls les clips `pass` |

**Version retenue pour l'article :** 1 076 / 131 / 139.

### 8.5 Scratch tier (non utilisé pour l'entraînement)

- 45 187 lignes, 44 962 retenues, 44,166 h (`reports/scratch_v2/dataset_stats.json`).
- Sources : `anassdabaghi/tts_darija`, `ayoubkirouane/darija-stt-mix`, `Fahd1199/darija-tts`, `Snousnou/Moroccan-Darija-ASR`.
- Servent seulement de source de phrases de test, à l'exception du jeu de phrases de la section 10.

---

## 9. Étape 6 — Sources, licences et statut juridique

Cinq questions sont distinguées pour chaque source : accessibilité technique, licence déclarée, licence confirmée auprès de la source, autorisation d'entraînement, autorisation de redistribution.

| Source | Accessibilité | Licence déclarée | Licence confirmée | Entraînement | Redistribution |
|---|---|---|---|---|---|
| DVOICE (dvoice_darija_v1_1) | Publique | CC-BY-4.0 (carte Hugging Face) | Non (Zenodo non vérifié) | Non confirmé | Non confirmé |
| Tachelhiyt-Darija, côté darija | Publique | MIT (YAML) | Non : aucun fichier LICENSE | Non confirmé (décision de l'équipe) | Non confirmé |
| DODa audio | Conditionnée (gated) | « MIT » annoncé par l'API | Non | Non | Non |
| ai-ssam/darija-tts-8400 | Publique | « other » | Non | **Exclu** | **Exclu** |
| MoulSot-Full (atlasia) | Publique | Aucune déclarée | Non | Non | Non |
| Scratch tier | Variable | Voir `outputs/reports/license_audit.csv` | Non | Non confirmé | Non confirmé |

**Principe appliqué :** une licence non vérifiée n'est jamais présentée comme confirmée, et une source sans licence déclarée n'est pas présentée comme librement réutilisable.

### 9.1 ai-ssam/darija-tts-8400 : données synthétiques

- 8 400 clips, 20,7 h, un seul locuteur.
- Générés par Gemini 3.1 Flash TTS, sans relecture humaine (selon l'inventaire des sources du projet).
- **Exclus** : entraîner un TTS sur la sortie d'un autre TTS risque de reproduire ses erreurs, et les conditions d'utilisation du générateur n'ont pas été vérifiées.
- Aucun clip synthétique n'est dans le corpus ni dans les résultats.

### 9.2 DODa audio

- L'audit de licence n'a pas pu lire la carte sans connexion.
- La licence « MIT » affichée par l'API n'est pas confirmée.
- Le jeu n'a pas été téléchargé.

---

## 10. Étape 7 — Intégration des cinq familles de modèles

Cinq familles de modèles évaluées au total. Quatre sont intégrées à l'interface principale et mesurées sous Windows (**quatre configurations**). SpeechT5 fine-tuné (voix fixe 6) n'est pas dans cette interface.

| Modèle | Statut | Environnement | Entrée | Données d'entraînement | Précision / remarque |
|---|---|---|---|---|---|
| MMS-ara (`facebook/mms-tts-ara`, VITS) | Pré-entraîné, intégré | Principal, CPU | Arabe | Non applicable | Licence **CC-BY-NC-4.0** |
| DarijaTTS 500M (`KandirResearch/DarijaTTS-v0.1-500M`) | Pré-entraîné, intégré | `darijatts`, CPU | Arabe | Non applicable | bfloat16 ; codec WavTokenizer |
| SpeechT5 fine-tuné, voix fixe 6 | Fine-tuning sur DODa Audio (12 743 paires) ; notebook `notebooks/Darija_TTS.ipynb` (branche `app`) : 4 000 pas maximum, learning rate 1e-4, réchauffement 500 ; la fiche indique 5 000 pas à 3e-5 (conflit ouvert) | Mesures complémentaires sur Google Colab, CPU, 4 threads ; code des vingt phrases non retrouvé | **Latin** (translittération, mapping vérifié dans `normalisation.json`) | DODa Audio (droits à confirmer) | Voix fixe 6 (imposée par l'application) ; HiFi-GAN (usage dans les mesures non confirmé) |
| Modèle A (VITS) | Entraîné localement depuis zéro (checkpoint 6000) | Coqui, sous-processus | Arabe | `darija_v2`, 43 722 enregistrements (configuration) ; jeu absent du projet local | Recharge 1 Go à chaque requête |
| Habibi-TTS MAR (base F5-TTS) | Pré-entraîné, intégré | `habibi`, sous-processus | Arabe | Non applicable | Pic mesuré 3,39 Go ; environ 3 Go de RAM libre requis |

**Non installés :** Habibi-TTS DODA et Golha Darija.

**Points à retenir :**
- Le modèle A **n'est pas** entraîné sur le corpus de phase 1 : sa configuration indique `darija_v2`, 43 722 enregistrements, avec un chemin Colab. Ce jeu n'est pas dans le projet local.
- SpeechT5 fine-tuné est entraîné sur DODa Audio. Valeurs lues dans `notebooks/Darija_TTS.ipynb` (branche `app`) : 12 743 paires, division 0,95/0,05 (graine 42), limites 200 jetons et 800 trames, lot 4 × 8, 4 000 pas, learning rate 1e-4, réchauffement 500. La fiche de l'auteur (`models/speecht5-darija/SpeechT5_Dataset_et_Entrainement.pdf`) indique 5 000 pas à 3e-5 et 200 pas de réchauffement ; le notebook `Darija_TTS_v3` cité par la fiche n'a été retrouvé dans aucune branche. Conflit ouvert. Droits DODa à confirmer.
- Voix 6 : utilisée sur Colab, elle correspond au modèle SpeechT5 local du projet, selon la confirmation de l'origine du modèle et de cette voix par un membre du groupe. L'application exige une entrée `voix_6` dans `voices.npz`, mais les notebooks de la branche `app` ne créent que `voix_1` à `voix_3` ; le `voices.npz` local (non modifié) ne contient que ces trois entrées.
- Point à préciser pour SpeechT5 : le processeur Colab n'est pas indiqué dans les sorties disponibles.
- Checkpoint final et embeddings : le notebook de test affiche le run Drive `run_9a6b1ed5` ; aucun fichier local ne relie ce run à `models/speecht5-darija/`. Notebook d'entraînement : disponible dans la branche `app` (`Darija_TTS.ipynb`) ; le notebook `Darija_TTS_v3` de la fiche reste introuvable.
- Taux de réussite des générations SpeechT5 sur Colab : non établi ; le code de mesure des vingt phrases n'est présent dans aucune branche consultée, et aucun journal n'a été retrouvé. Usage de HiFi-GAN dans les mesures : non confirmé. Schéma TikZ de l'article : non compilé (aucun compilateur LaTeX sur le PC).

---

## 11. Étape 8 — Benchmark CPU (temps, RAM)

### 11.1 Protocole

- Machine : 4 threads PyTorch (`torch.set_num_threads(4)`), un modèle après l'autre.
- Textes : les trois premières phrases du jeu seedé (graine 13) pour les modèles arabes ; trois phrases latines écrites pour SpeechT5.
- Mesures par phrase : latence (temps de synthèse), durée audio, RTF = latence / durée, mémoire vive pic du processus et de ses enfants (échantillonnage 50 ms), temps total.
- Appel de chauffe non compté pour les modèles chargés en mémoire.
- Modèle A et Habibi : le chargement du point de contrôle est inclus dans la latence.
- Mémoire : psutil pour la plupart ; API Windows `PeakWorkingSet` pour DarijaTTS (environnement sans psutil).

### 11.2 Résultats (CSV `paper/data/bench_main.csv` et `bench_darijatts.csv`)

| Modèle | Générations | Durée audio (s) | RTF médian | Latence médiane (s) | RAM max (Mo) |
|---|---:|---:|---:|---:|---:|
| MMS-ara | 3/3 | 16,21 | 0,252 | 1,42 | 467 |
| DarijaTTS 500M | 3/3 | 6,76 | 12,85 | 29,84 | 2 561 |



| Modèle A (VITS) | 3/3 | 8,02 | 7,10 | 19,37 | 2 708 |
| Habibi-TTS MAR | 3/3 | 11,05 | 43,65 | 164,21 | 3 390 |

**Vérifications :** 21 générations (12 du protocole Windows actuel, 9 SpeechT5 historiques), 0 erreur ; RTF = latence / durée (écart < 0,005) ; valeurs identiques entre CSV, `aggregate_models.csv` et l'article.

### 11.3 Lecture prudente

- Trois phrases par configuration : évaluation **exploratoire** du coût d'inférence, sans robustesse statistique.
- Le RTF mesure le coût de calcul, pas la qualité. **Un RTF bas ne signifie pas une meilleure voix.**
- Les mesures Windows de SpeechT5 (trois voix) sont retirées de l'article. Les mesures Colab de SpeechT5 fine-tuné (voix 6, 20 phrases latines) sont présentées à part : RTF médian 1,226 ; RTF moyen 1,595 ; latence médiane 2,229 s ; RAM médiane 1 748,24 MiB ; RAM maximale 1 786,37 MiB. Source : captures dans `models/speecht5-darija/` (graphiques RTF, latence et RAM par phrase, et tableau de synthèse). Ne pas les comparer directement aux mesures Windows.
- Le README du projet donne d'autres ordres de grandeur (DarijaTTS ~10x, Model A ~11x, Habibi ~40x) : ils ne sont pas reproduits à l'identique, et l'article le signale.

### 11.4 Mesures complémentaires MMS

| Échantillon | Phrases | Durée | RTF médian | Latence médiane |
|---|---:|---:|---:|---:|
| `reports/eval_v4/zero_shot_mms/speed.json` | 10 | 40,69 s | 0,224 | 0,885 s |
| `reports/eval_v4/model_c_zero_shot/speed.json` | 20 | 86,4 s | 0,209 | 0,982 s |

Ces médianes suivent la convention « valeur haute » du script d'évaluation (indice `n//2`). La médiane statistique standard donne 0,217 pour les 10 phrases et 0,9725 s de latence pour les 20.

### 11.5 Mesures exploratoires non conservées

- DarijaTTS : une première exécution donnait 9,46 à 10,04 (avant la correction de la mesure de mémoire) ; la mesure retenue donne 12,51 à 13,17.
- Habibi : une phrase très courte (1,6 s d'audio) donnait 119 fois le temps réel.

Ces valeurs ne sont pas dans des CSV conservés. L'article les signale comme telles.

### 11.6 Figures

Dossier `paper/figures/` (générées par `paper/make_figures.py` à partir des CSV) :
- `duration_hist.pdf` : distribution des durées (Figure 1 de l'article)
- Figure 2 de l'article : architecture (TikZ dans `main.tex`)
- `rtf_models.pdf` : RTF médian (Figure 3)
- `latency_models.pdf` : latence médiane (Figure 4)
- `ram_models.pdf` : RAM pic maximale (Figure 5)

L'axe des abscisses est fixé à 1,2 × la valeur maximale, avec une assertion : aucune barre n'est coupée. Vérification visuelle non faite (voir Overleaf).

---

## 12. Étape 9 — Tests logiciels

- Commande : `python -m pytest -q tests` (Python principal).
- Résultat : **44 réussis, 0 échec** (exécution du 6 décembre 2026, environ 21 s).
- Fichiers de tests : `test_audit_speaker_ids.py`, `test_build_final_v4.py`, `test_checkpointing.py`, `test_prepare.py`, `test_prepare_colab_dataset.py`, `test_speaker_discovery.py`, `test_split_scratch.py`, `test_zero_shot_gui.py`.
- Vérification du 6 décembre 2026 (après nettoyage) : **44 réussis** dans le projet local (modèles présents).
- Sur un clone sans le dossier `models/` : **31 réussis, 2 fichiers en erreur à l'import** (`test_build_final_v4.py`, `test_zero_shot_gui.py`). Cause : `tools/tts_test_gui.py` et `scripts/build_final_v4.py` lisent `models/mms-tts-ara/vocab.json` à l'import. Une version tolérante à cette absence existe dans l'historique de `master` (commit `8256ea0`) ; elle n'a pas été reprise, car le projet local est la référence.
- Le test `test_prepare_colab_dataset.py` utilise un jeu synthétique (quatre WAV 16 kHz générés), sans dépendre des données de la sauvegarde.

**Tests de génération (hors pytest) :** 21 générations du benchmark (12 du protocole Windows actuel, 9 SpeechT5 historiques) + 30 générations MMS complémentaires = **51 générations, 0 échec**. Ce taux ne vaut que pour les phrases testées. Les vingt phrases SpeechT5 évaluées sur Google Colab ne sont pas incluses dans ce total.

---

## 13. Étape 10 — Article scientifique (`paper/`)

### 13.1 Contenu

- Titre : « Construire un laboratoire de synthèse vocale pour le darija marocain : préparation des données, intégration de modèles et évaluation sur CPU ».
- Auteurs : Haytam Lamrhnbar, Abderrahim Es-sousy, Noura Rifafi.
- Affiliation : Faculté des Sciences Semlalia, Université Cadi Ayyad, Maroc.
- Emails : retirés de la version publique (données personnelles). À confirmer par chaque auteur et à réinsérer localement.
- Classe : `\documentclass[sigconf]{acmart}`, pdfLaTeX, paquets `babel` (français), `tikz`, `tabularx`.
- Structure : introduction et problématique (RQ1–RQ3), état de l'art (tableau comparatif), objectifs O1–O5, méthodologie (données, architecture, modèles, protocole, métriques), résultats (tableaux A/B/C, figures), discussion (bilan, limites, ablation future), conclusion et perspectives.
- Remerciements au Professeur Mohamed-Amine Chadi.

### 13.2 Fichiers

| Fichier | Rôle |
|---|---|
| `paper/main.tex` | Manuscrit complet |
| `paper/references.bib` | Bibliographie (style ACM-Reference-Format) |
| `paper/figures/*.pdf` | Quatre figures générées |
| `paper/data/aggregate_models.csv` | Agrégat par modèle |
| `paper/data/bench_main.csv`, `bench_darijatts.csv` | Mesures brutes |
| `paper/data/*.log` | Journaux du benchmark |
| `paper/make_figures.py` | Génère figures et agrégat |
| `paper/README.md` | Instructions Overleaf |
| `paper/AUDIT_SCIENTIFIQUE.md` | Rapport d'audit |
| `paper/VERIFICATION_CLAIMS.md` | Traçabilité des chiffres |
| `paper/CHANGELOG_PAPER.md` | Journal des corrections |
| `paper/REVISION_REPORT.md` | Rapport de révision précédent |

### 13.3 Statut de compilation

- **Non compilé.** Aucun moteur LaTeX n'est installé sur la machine, et il n'a pas été installé.
- Vérifications statiques effectuées : accolades équilibrées, 20 environnements appariés, étiquettes uniques, références et citations résolues, figures présentes, aucun texte de placeholder (conférence, DOI, ISBN, adresses fictives).
- La compilation et la mise en page doivent être vérifiées sur Overleaf.

### 13.4 Corrections appliquées (résumé)

- Corpus : « corpus d'entraînement » remplacé par « corpus préparé ». DVOICE est non partitionné.
- Modèle A : données `darija_v2` indiquées (et non le corpus de phase 1).
- Attribution corrigée : les 181 rejetés et 78 signalés appartiennent au côté zgh, non utilisé.
- Motifs de rejet et de signalement remplacés par ceux observés.
- Durées par partition ajoutées.
- DODa : retrait des chiffres non vérifiés.
- Gemini : nommé « Gemini 3.1 Flash TTS ».
- Références : auteurs de Habibi (9) et de MMS (16, à confirmer sur le PDF JMLR) complétés ; P.800 confirmé à 1996 (édition en vigueur).
- F5-TTS : RTF 0,15 attribué à la version 1 du préprint.

---

## 14. Étape 11 — Audit scientifique et corrections

Audit demandé : vérifier chaque chiffre dans son fichier source, corriger les divergences, produire des traces.

**Résultats principaux :**
- Tous les chiffres du corpus, du benchmark et du MMS complémentaire ont été recalculés à partir des fichiers : concordance confirmée (détails dans `paper/VERIFICATION_CLAIMS.md`).
- Huit incohérences détectées et corrigées (`paper/AUDIT_SCIENTIFIQUE.md`, section 2).
- Une erreur d'attribution (zgh/darija) corrigée.
- Une erreur de nature (modèle A présenté comme entraîné sur le corpus de phase 1) corrigée.

**Éléments non résolus :**
- Droits sur DODa Audio pour le fine-tuning de SpeechT5 ; notebook `Darija_TTS_v3` introuvable dans les branches (conflit de paramètres avec `Darija_TTS.ipynb`).
- Disponibilité locale de `darija_v2`.
- Licences DVOICE (Zenodo non vérifié), Tachelhiyt (LICENSE_UNCLEAR), DODa, scratch tier.
- Auteurs de huit références non vérifiés en ligne.
- Liste complète des auteurs de MMS (à confirmer sur le PDF JMLR).
- Affiliation : la ville (Marrakech) n'est pas incluse, conformément à votre consigne précédente.

---

## 15. Étape 12 — Git, GitHub et Pull Request

### 15.1 État du dépôt local

- Le dossier du projet n'est pas un dépôt Git. Le travail Git se fait dans une copie de travail hors projet.
- Les fichiers publiés sont ceux du projet local validé. Les fichiers ignorés par `.gitignore` ne sont pas publiés.

### 15.2 Historique des opérations GitHub

1. Première tentative de push bloquée par le système de permissions.
2. Pull requests #1 (`local-update`) et #2 (`fix/main-stabilization`) fusionnées dans `master` par leurs auteurs.
3. Le 6 décembre 2026, le README de `master` a été remplacé directement (commit `b97a1d6`), sans pull request. Ce commit n'a pas été annulé ; la synchronisation ci-dessous le remplace par la version complète.
4. Synchronisation, branche `sync/lab-final-2026-12-06` :
   - suppression de 117 fichiers présents sur `master` mais absents du projet local : ancien pipeline (`src/`, scripts numérotés et `v2_*`, tests, configurations, rapports, splits). Leur contenu reste dans l'historique ;
   - copie du projet local validé : nouveau `README.md`, `DATA_LICENSE_AND_CONSENT.md`, `RAPPORT_PROJET.md`, `.gitignore` fusionné.
   - fichiers conservés pour la licence et la provenance : `configs/sources.yaml`, `configs/licenses_verified.yaml`, `outputs/tts_v2/NOTICE.md`, `outputs/tts_v2/dataset_version.json` (copies restaurées depuis `D:\darija-tts`, SHA-256 vérifiés le 2026-12-07) ; `data/processed/tts_final_v2/NOTICE.md` (présent). Absents du dossier du projet : `LICENSE`, `docs/dataset_acquisition.md`, `docs/recording_protocol.md`. Vérification des licences **incomplète** : toutes les sources sont `pending` dans `licenses_verified.yaml`.
5. Aucun `git push --force`, aucune réécriture d'historique, aucune fusion automatique.
6. Sauvegarde : bundle Git de `master` avant synchronisation (état `b97a1d6`), vérifié avec `git bundle verify`.

### 15.3 Points restant à trancher

- **Licence du code** : `LICENSE` (MIT) reste sur GitHub et n'est pas dans le dossier local. Son périmètre et son application au laboratoire sont à confirmer par le propriétaire du dépôt.
- **Licences des données** : DVOICE (CC-BY-4.0 contre CC0) et `anassdabaghi/tts_darija` (Apache-2.0 contre CC-BY-4.0) ne sont pas résolus. Voir `DATA_LICENSE_AND_CONSENT.md`.
- **Historique** : les anciens splits et métadonnées restent dans l'historique (`8256ea0` et antérieurs). Les en retirer exigerait une réécriture, non effectuée.

### 15.4 Modèles et Git LFS

- Aucun poids de modèle n'est publié sur `master`. Les poids Habibi sont sur `habibi-interface` (Git LFS). MMS, DarijaTTS et le codec se téléchargent depuis Hugging Face. SpeechT5 et Model A restent locaux.
- Aucun téléchargement de modèle pendant cette synchronisation.

## 15bis. Fichiers du projet, rôle et état

### 15bis.1 Scripts (`scripts/`)

| Script | Rôle |
|---|---|
| `download.py` | Téléchargement des sources publiques (Hugging Face) |
| `prepare.py` | Conversion 16 kHz mono PCM_16, contrôle qualité, dédoublonnage, métadonnées |
| `audit_speaker_ids.py` | Audit des identifiants de locuteurs |
| `cluster_speakers.py` | Regroupement des enregistrements par locuteur présumé |
| `extract_speaker_embeddings.py` | Empreintes vocales ECAPA-TDNN (modèle pré-entraîné, rien n'est entraîné) |
| `validate_speaker_clusters.py` | Validation des regroupements |
| `speaker_quality_report.py` | Rapport qualité par locuteur |
| `split_scratch.py` | Partition du scratch tier au niveau de l'énoncé |
| `split_scratch_speaker.py` | Partition du scratch tier par locuteur présumé, avec mesure de fuite |
| `build_final.py`, `build_final_v4.py` | Constructions des exports finaux (v4 contrôlé par tests) |
| `eval_tts_speed.py` | Évaluation de vitesse MMS (`--data` obligatoire) |
| `bench_models.py` | Benchmark des sept configurations (RTF, latence, RAM) |

### 15bis.2 Outils (`tools/`)

| Fichier | Rôle |
|---|---|
| `tts_test_gui.py` | Interface web (port 7860), dispatch des modèles, mesures |
| `model_a_synthesize.py` | Inférence Model A dans l'environnement Coqui |

### 15bis.3 Tests (`tests/`)

Huit fichiers pytest, 43 tests au total, tous réussis (voir section 12). Le 6 décembre, 44 tests étaient réussis ; le test de refus de l'alphabet arabe pour SpeechT5 a été retiré avec l'entrée SpeechT5 de l'interface principale.

### 15bis.4 Configurations (`configs/`)

- `phase1.json` : configuration du corpus de phase 1.
- `scratch.json` : configuration du scratch tier.
- `speaker_discovery.json` : configuration de la découverte de locuteurs.

### 15bis.5 Colab (`colab/`)

- `darija_mms_finetuning.ipynb` : notebook d'affinage MMS.
- `checkpointing.py` : sauvegarde de points de contrôle (le nom contient « checkpoint » mais ce n'est pas un poids).
- `prepare_colab_dataset.py` : préparation d'un jeu pour Colab.
- `patch_upstream.py` : correctif appliqué à un dépôt amont.

---

## 16. Limites et risques

### 16.1 Limites scientifiques

- **Pas de mesure de qualité** : aucun WER, CER ni MOS. Aucune conclusion sur l'intelligibilité ni la naturalité.
- **Échantillon réduit** : trois phrases par configuration ; résultats exploratoires, sans intervalle de confiance.
- **Comparaison imparfaite** : SpeechT5 utilise d'autres phrases ; les environnements ont des versions différentes ; Model A et Habibi incluent le chargement dans la latence.
- **Diversité des locuteurs** : 25 locuteurs, seulement dans le sous-corpus Tachelhiyt. DVOICE n'a pas d'identifiant.
- **Pas d'ablation** : le protocole est décrit comme travail futur, aucun résultat n'existe.

### 16.2 Limites juridiques et de provenance

- Licences non confirmées pour DVOICE, Tachelhiyt, DODa, scratch tier et MoulSot.
- ai-ssam est synthétique et exclu.
- Les modèles MMS (CC-BY-NC) ne peuvent pas servir à un usage commercial.
- Les données GitHub v1/v2 ont un statut juridique en conflit ou non résolu pour une partie importante.

### 16.3 Limites techniques

- Machine modeste : 4 cœurs, 7,8 Go de RAM. Les modèles lourds tournent un à la fois.
- Habibi peut planter sous ~3 Go de RAM libre.
- Les modèles de sous-processus (Model A, Habibi) rechargent leurs poids à chaque requête : latence élevée.
- Bruit de fond faible sur SpeechT5 et Model A (mesuré, non corrigé).

### 16.4 Risques de dépôt

- Fusion de `local-update` dans `master` : supprimerait 123 fichiers distants, **à éviter**.
- `.gitignore` : perte de protections (fichiers sensibles, consentements, poids) si la version locale est fusionnée telle quelle.
- README : perte des sections juridiques si la version locale remplace celle de `master`.
- Le push et la PR n'ont pas été testés contre les permissions du compte.

---

## 17. Problèmes ouverts et prochaines actions

| # | Problème | Action proposée | Responsable |
|---|---|---|---|
| 1 | README et `.gitignore` sur GitHub | Fait : README remplacé sur `master` (b97a1d6) puis synchronisation complète par la branche `sync/lab-final-2026-12-06`. Relecture et fusion à faire | Utilisateur |
| 2 | Pull request de synchronisation | À fusionner après relecture. Aucune fusion automatique | Utilisateur |
| 3 | Compilation LaTeX | Compilation non faite dans l'environnement de travail. À faire sur Overleaf (pdfLaTeX) | Utilisateur |
| 4 | Liste des auteurs MMS | Vérifier sur le PDF JMLR | Auteurs |
| 5 | Emails et affiliation des auteurs | Retirés de la version publique (`[to be confirmed]`). Chaque auteur confirme ses coordonnées | Auteurs |
| 6 | Données d'entraînement SpeechT5 | DODa Audio selon la fiche technique ; notebook à ajouter au dépôt pour vérification ; droits à confirmer | Équipe |
| 7 | Jeu `darija_v2` | Présence et provenance non vérifiées dans ce projet | Équipe |
| 8 | Licences DVOICE et `anassdabaghi/tts_darija` | Conflits non résolus (voir `DATA_LICENSE_AND_CONSENT.md`) | Équipe |
| 9 | Évaluation perceptuelle (MOS) | Panel d'auditeurs natifs à organiser | Équipe |
| 10 | WER / CER | ASR darija fiable à trouver | Équipe |
| 11 | Benchmark étendu | 20 à 30 phrases, répétitions | Équipe |
| 12 | Ablation du pipeline | Protocole décrit, à exécuter | Équipe |
| 13 | Doublons de modèles | Décision de nettoyage (aucune suppression sans accord) | Utilisateur |
| 15 | Import de `tools/tts_test_gui.py` et `scripts/build_final_v4.py` sans `models/` | Rendre la lecture du vocabulaire tolérante à l'absence du fichier (version de `master` à `8256ea0`), après décision sur la version de référence | Utilisateur |
| 14 | Licence du code (MIT) | Confirmer si MIT s'applique au laboratoire ; ajouter `LICENSE` au dossier local si oui | Utilisateur |

---

## Annexe A — Chemins des fichiers importants

| Élément | Chemin |
|---|---|
| Dossier du projet | `<projet>` |
| Rapport Markdown (ce document) | `<projet>\RAPPORT_PROJET.md` |
| Rapport PDF | `<projet>\RAPPORT_PROJET.pdf` |
| Interface web | `<projet>\tools\tts_test_gui.py` |
| Benchmark | `<projet>\scripts\bench_models.py` |
| Article | `<projet>\paper\main.tex` |
| Bibliographie | `<projet>\paper\references.bib` |
| Données benchmark | `<projet>\paper\data\` |
| Figures | `<projet>\paper\figures\` |
| Audit scientifique | `<projet>\paper\AUDIT_SCIENTIFIQUE.md` |
| Traçabilité | `<projet>\paper\VERIFICATION_CLAIMS.md` |
| Journal des corrections | `<projet>\paper\CHANGELOG_PAPER.md` |
| Métadonnées finales (lecture seule) | `<racine>\_backup_old_tts_darija_data_2026-12-05\old_data\final_darija_tts\metadata\metadata.csv` |
| Statistiques du pipeline | `<projet>\reports\dataset_stats.md` |
| Licences | `<projet>\outputs\reports\license_audit.csv` |
| Copie Git de travail | `<copie de travail Git, hors projet>` |

---

## Annexe B — Commandes utiles

```
# Interface web
<racine>\envs\darijatts\Scripts\python.exe tools\tts_test_gui.py

# Tests
python -m pytest -q tests

# Figures et agrégat
python -I paper\make_figures.py --metadata "<racine>\_backup_old_tts_darija_data_2026-12-05\old_data\final_darija_tts\metadata\metadata.csv"

# Benchmark (exemple)
python scripts\bench_models.py --models mms-ara model-a habibi-mar speecht5-voix1 --out paper\data\bench_main.csv
```

---

## Annexe C — Glossaire

- **TTS** : synthèse vocale (text-to-speech).
- **RTF** (facteur temps réel) : temps de synthèse divisé par la durée audio produite. RTF < 1 signifie plus rapide que le temps réel.
- **RAM pic** : mémoire vive maximale utilisée pendant l'appel (processus et enfants).
- **WER / CER** : taux d'erreur de mots / de caractères, mesurés après transcription par un ASR.
- **MOS** : score moyen d'opinion, obtenu par un panel d'auditeurs.
- **Zero-shot** : utilisation d'un modèle sans entraînement sur la langue cible.
- **Gated** : jeu de données dont l'accès est conditionné par l'acceptation de conditions.
- **Speaker-disjoint** : partitions où aucun locuteur n'apparaît dans deux partitions.
- **Scratch tier** : jeu de données secondaire, non utilisé pour l'entraînement de l'article.
- **Mojibake** : texte mal décodé (ici, arabe doublement encodé).
