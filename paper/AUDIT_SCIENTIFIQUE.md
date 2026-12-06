# Audit scientifique de l'article

Article : « Construire un laboratoire de synthèse vocale pour le darija marocain : préparation des données, intégration de modèles et évaluation sur CPU ».
Statut : **non compilé** (aucun moteur LaTeX local ; vérification statique seulement). **Non prêt à soumettre** : voir section 8.

## 1. Fichiers consultés

| Fichier | Rôle | Présent |
|---|---|---|
| `paper/main.tex` | Manuscrit | oui |
| `paper/references.bib` | Bibliographie | oui |
| `paper/README.md`, `paper/REVISION_REPORT.md` | Instructions, rapport précédent | oui |
| `paper/figures/*.pdf` (4 fichiers) | Figures 1, 3, 4, 5 ; figure 2 = TikZ dans `main.tex` | oui |
| `paper/data/aggregate_models.csv`, `bench_main.csv`, `bench_darijatts.csv` | Benchmark | oui |
| `paper/data/*.log` | Journaux du benchmark | oui (non recoupés) |
| `paper/make_figures.py` | Génération des figures et de l'agrégat | oui |
| Backup `old_data\final_darija_tts\metadata\metadata.csv` | Métadonnées finales (lecture seule) | oui |
| Même dossier : `rejected.csv`, `review.csv`, `train.csv`, `validation.csv`, `test.csv`, `unassigned.csv` | Partitions et rejets | oui |
| `reports/dataset_stats.md`, `reports/dataset_stats.json` | Statistiques du pipeline | oui |
| `reports/scratch_v2/dataset_stats.json` | Statistiques du scratch tier | oui |
| `reports/source_discovery.md`, `outputs/reports/license_audit.csv` | Sources et licences | oui |
| `reports/eval_v4/zero_shot_mms/speed.json` (10 items), `reports/eval_v4/model_c_zero_shot/speed.json` (20 items) | Mesures MMS complémentaires | oui |
| `models/model-a-vits-scratch/config.json` | Configuration d'entraînement du modèle A | oui |
| `models/speecht5-darija/config.json`, `normalisation.json`, `voices.npz` | SpeechT5 | oui (pas de config de données) |
| `tools/tts_test_gui.py`, `scripts/bench_models.py` | Intégration et mesure | oui |
| `README.md` (racine) | Tableau des modèles | oui |
| Tests `pytest tests` | 44 tests | exécutés : 44 réussis |

Fichiers absents ou non recoupés : le jeu `darija_v2` (référencé dans la configuration du modèle A, absent du projet local) ; les journaux `.log` du benchmark ; les CSV des mesures exploratoires (DarijaTTS 9,46–10,04 et Habibi 119) ; le PDF JMLR de MMS ; la carte DODa (illisible sans connexion).

## 2. Incohérences détectées et leur traitement

| # | Incohérence | Cause identifiée | Version retenue |
|---|---|---|---|
| 1 | 1 106/135/144 (dataset_stats) vs 1 076/131/139 (article) | Le rapport compte les lignes `pass` **et** `flagged` du côté darija : 1 106+135+144 = 1 385 = 1 346 + 39. Les métadonnées finales ne gardent que les `pass`. | **1 076/131/139** (métadonnées finales) |
| 2 | 181 rejetés / 78 signalés attribués au côté darija | Ces chiffres appartiennent au **côté tachelhiyt (zgh)**, non utilisé. L'article les attribuait à tort au côté darija. | Côté darija : 1 346 retenus, 39 signalés, 1 rejeté ; zgh signalé à part |
| 3 | 4,346 h (rapport) vs 4,301 h (article) | Le rapport inclut les clips signalés ; l'article compte les `pass` seuls. | **4,301 h** (`pass`) |
| 4 | DVOICE « corpus d'entraînement » | Aucune partition : `split = unassigned` pour les 2 951 clips. | DVOICE non partitionné, pas de trace d'entraînement |
| 5 | Modèle A « entraîné sur le corpus de phase 1 » | Sa configuration indique `darija_v2`, 43 722 enregistrements. | Corrigé : jeu `darija_v2`, non documenté localement |
| 6 | Motifs de rejet/signalement cités (trop court, silencieux…) | Non présents dans les rapports ; motifs observés : `duplicate_audio_of`, `placeholder_transcript`, `clipping`, `no_letters`. | Motifs observés seulement |
| 7 | DODa « 12 743 phrases, 9 h 46 » | Non vérifié ; la carte n'est pas lisible sans connexion. | Retiré |
| 8 | Gemini « TTS » | L'inventaire des sources indique Gemini 3.1 Flash TTS. | Corrigé |

Aucune de ces divergences ne change un chiffre du benchmark.

## 3. Chiffres vérifiés dans les fichiers sources

### Corpus (métadonnées finales, lignes `pass`)

- Total : 4 297 clips ✓ ; durée : 3,298 h (DVOICE) + 1,003 h (Tachelhiyt) = 4,301 h ✓.
- DVOICE : 2 951 clips, 3,298 h, moyenne 4,02 s, 0 locuteur, `unassigned` ✓.
- Tachelhiyt-Darija : 1 346 clips, 1,003 h, moyenne 2,68 s, 25 locuteurs (13 / 5 / 7) ✓.
- Partitions Tachelhiyt : 1 076 / 131 / 139 ✓ ; heures 0,808 / 0,103 / 0,091 ✓ (somme 1,002 h, arrondi).
- Aucun locuteur dans deux partitions ✓ (contrôle exécuté).
- Fréquence d'échantillonnage : 16 000 Hz pour les 4 297 clips ✓.
- Licences : DVOICE `CC-BY-4.0`, statut `LICENSE_VERIFIED` (déclaration du dépôt) ; Tachelhiyt `MIT`, statut `LICENSE_UNCLEAR` ✓.
- Rejets : 25 (24 doublons DVOICE + 1 transcription factice Tachelhiyt) ✓.
- Signalements : 55 (16 `no_letters` DVOICE + 39 `clipping` Tachelhiyt) ✓.
- Scratch tier : 45 187 lignes, 44 962 retenues, 44,166 h ✓ (`scratch_v2/dataset_stats.json`).

### Benchmark (CSV recalculés)

- 21 générations (7 × 3), 0 erreur ✓.
- RTF = latence / durée ✓ (écart maximal < 0,005).
- Valeurs médianes, durées totales et RAM maximales identiques à l'article pour les 7 configurations ✓ (détail dans `VERIFICATION_CLAIMS.md`).
- MMS complémentaire : 10 items (40,69 s audio) et 20 items (86,4 s audio), 0 erreur ✓ ; RTF médian (convention valeur haute) 0,224 et 0,209 ✓ ; latence médiane (valeur haute) 0,885 s et 0,982 s ✓ ; médiane statistique 0,873 s et 0,9725 s, la convention étant déclarée dans l'article ✓.
- Tests : `pytest tests` → 44 réussis ✓.
- Générations totales : 21 + 30 = 51 ✓.

## 4. Modèles et licences

| Modèle | Statut | Données d'entraînement | Licence / restriction | Non confirmé |
|---|---|---|---|---|
| MMS-ara | intégré (pré-entraîné) | non applicable | CC-BY-NC-4.0 (dépôt) | — |
| DarijaTTS 500M | intégré, précision bf16 (`tts_test_gui.py` l. 163) | non applicable | non relevée dans les fichiers | licence |
| SpeechT5 voix 1–3 | fine-tuné localement (4 001 pas, selon README) ; un modèle, trois embeddings | **non documentées localement** | non relevée | données, licence |
| Modèle A (VITS) | entraîné localement depuis zéro (checkpoint 6000) | `darija_v2`, 43 722 enregistrements (config) | non relevée | disponibilité de `darija_v2` |
| Habibi-TTS MAR | intégré (pré-entraîné) | non applicable | non relevée | licence |

Le modèle A n'est **pas** entraîné sur le corpus de phase 1 d'après sa configuration.

Sources de données :

| Source | Accessibilité | Licence déclarée | Licence confirmée | Entraînement autorisé | Redistribution autorisée |
|---|---|---|---|---|---|
| DVOICE | publique | CC-BY-4.0 (carte HF) | non (Zenodo non vérifié) | non confirmé | non confirmé |
| Tachelhiyt-Darija (côté darija) | publique | MIT (YAML) | non : pas de fichier LICENSE, `LICENSE_UNCLEAR` | non confirmé | non confirmé |
| DODa audio | conditionnée (gated) | « MIT » annoncé par l'API | non | non | non |
| ai-ssam/darija-tts-8400 | publique | « other » | non | exclu du projet | exclu |
| Scratch tier | variable | voir `license_audit.csv` | non | non confirmé | non confirmé |

Aucune source sans licence confirmée n'est présentée comme librement réutilisable dans l'article. La restriction est signalée dans la section 4.1 et dans la limite 7.2.

## 5. Benchmark : limites méthodologiques

- Trois phrases par configuration : évaluation exploratoire du coût d'inférence, sans robustesse statistique.
- SpeechT5 utilise des phrases latines différentes : RTF seulement, pas de comparaison de contenu.
- Modèle A et Habibi rechargent leur point de contrôle à chaque requête : latence incluant le chargement.
- Environnements différents (versions de torch et transformers) ; mémoire mesurée par deux méthodes (psutil pour la plupart, pic du processus Windows pour DarijaTTS, qui n'a pas psutil).
- Les mesures de DarijaTTS (9,46–10,04) et de Habibi (119) ne sont pas conservées dans les CSV ; le texte les signale comme telles.

## 6. Références

Vérifiées en ligne :
- `pratap2024mms` : JMLR vol. 25, n° 97, pp. 1–52, 2024 ✓. Liste à 16 auteurs issue d'une fiche universitaire ; la page Meta en omet 3. **À confirmer sur le PDF JMLR.**
- `chen2026habibi` : 9 auteurs, arXiv 2601.13802, janvier 2026 ✓.
- `itu2016p800` : ITU-T P.800 édité 08/96, « in force » ; année 1996 ✓ (le nom de la clé reste `2016`, à renommer si besoin).
- `chen2024f5tts` : RTF 0,15 dans le résumé de la version 1 ✓ ; liste d'auteurs non confirmée.

Non vérifiées en ligne (listes abrégées ou mémoire) :
- `shen2018tacotron2`, `ren2019fastspeech`, `kim2021vits`, `ao2022speecht5`, `chen2024f5tts` (auteurs), `benelallam2021dvoice` (auteurs et DOI Zenodo), `doda_audio_card`, `outchakoucht2021doda`.

## 7. Limites scientifiques restantes

- Aucun WER, CER, MOS ni test perceptuel ; aucune conclusion sur la qualité vocale.
- Aucune ablation réalisée (travail futur).
- Diversité de locuteurs limitée à 25 (Tachelhiyt) ; DVOICE sans identifiant de locuteur.
- Licences incertaines pour DVOICE (Zenodo), Tachelhiyt (LICENSE_UNCLEAR) et DODa.
- Matériel limité (4 cœurs, 7,8 Go de RAM) ; Habibi plante sous ~3 Go de RAM libre (README).

## 8. Bilan

- **Corrigé** : les 8 incohérences de la section 2 ; l'attribution des 181 / 78 ; l'origine de l'écart de partition ; le statut du modèle A ; les motifs de rejet ; les durées par partition.
- **Vérifié** : corpus, partitions, locuteurs, benchmark (7 configurations), MMS complémentaire, 44 tests, 51 générations.
- **Incertain** : données de SpeechT5 ; disponibilité de `darija_v2` ; licences DVOICE (Zenodo), Tachelhiyt, DODa, scratch tier ; auteurs de 8 références ; liste JMLR de MMS.
- **Nouvelle expérience nécessaire** : WER/CER avec un ASR darija fiable ; MOS avec des auditeurs natifs ; benchmark avec 20 à 30 phrases et répétitions ; ablation du pipeline. Ces points doivent rester dans les perspectives.
- **Prêt pour une relecture académique ?** Oui, pour une relecture de fond, à condition de l'annoncer comme prototype de laboratoire avec mesures exploratoires. **Pas prêt pour une soumission** tant que les points incertains ci-dessus ne sont pas levés et que la compilation n'a pas été vérifiée sur Overleaf.
