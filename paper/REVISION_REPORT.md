# Rapport de révision de l'article

Périmètre : `paper/main.tex`, `paper/references.bib`, `paper/README.md`, `paper/make_figures.py`, figures et `paper/data/`.
Compilation : **non compilé**. Aucun moteur LaTeX n'est installé ; seules des vérifications statiques ont été faites. La vérification visuelle reste à faire sur Overleaf (pdfLaTeX).

## 1. Problèmes, actions et preuves

| Issue | Action taken | Evidence | Status |
|---|---|---|---|
| Corpus décrit comme « corpus d'entraînement » de 4 297 clips | Reformulé en « corpus préparé » ; précisé que DVOICE n'a aucune partition | `metadata.csv` : 2 951 DVOICE `split=unassigned` ; 1 346 Tachelhiyt `train/validation/test` | Corrigé |
| Modèle VITS présenté comme entraîné sur le corpus de phase 1 | Indiqué qu'il utilise `darija_v2` (43 722 enregistrements) | `models/model-a-vits-scratch/config.json` : `dataset_name=darija_v2`, `run_description` | Corrigé ; le jeu `darija_v2` n'est pas dans le projet local |
| Provenance des données d'entraînement de SpeechT5 | Déclarée non documentée localement | `models/speecht5-darija/` ne contient aucune configuration de données | Ouvert |
| Clips « humains » | Précisé qu'il s'agit de la déclaration des sources | Cartes des sources (non re-vérifiées en ligne) | Partiel |
| Chiffres de rejet/signalement du côté Tachelhiyt (181 rejets, 78 signalements, zgh) | Retirés du texte ; conflit documenté | `dataset_stats.md` : 1 386 / 1 127 / 78 / 181 ; `metadata.csv` + `rejected.csv` + `review.csv` : 1 346 / 39 / 1 pour le côté darija | Conflit non résolu dans les rapports ; le texte utilise les métadonnées finales |
| Motifs de contrôle qualité inventés (trop court, silencieux…) | Remplacés par les motifs observés | `rejected.csv` : `duplicate_audio_of`, `placeholder_transcript` ; `review.csv` : `clipping`, `no_letters` | Corrigé |
| Durées par partition manquantes | Ajoutées : 0,808 h / 0,103 h / 0,091 h | Calcul sur `metadata.csv` (somme 1,002 h, 1,003 h au total par arrondi) | Corrigé |
| Figure RTF : axe trop court pour Habibi (43,65) | `set_xlim(0, 1,2 × max)` avec assertion | `make_figures.py` régénéré depuis `bench_*.csv` | Corrigé (non vérifié visuellement) |
| Figure latence : axe trop court pour Habibi (164,21 s) | Même correction | idem | Corrigé (non vérifié visuellement) |
| Figure RAM : étiquettes | Aucun changement de style ; étiquettes par modèle inchangées | idem | Inchangé ; vérifier sur Overleaf |
| Valeurs du benchmark | Recalculées depuis les CSV : médianes, RAM max, sommes, cohérence RTF = latence / durée (écart < 0,005) | `verify_bench.py` | Vérifié, aucune valeur modifiée |
| Médiane MMS (10 phrases) : 0,885 s | Gardée, convention « valeur haute » déclarée | `speed.json` : `latency_median_s=0.885` ; médiane statistique = 0,873 | Vérifié, convention indiquée |
| 21 + 30 = 51 générations, 44/44 tests | Vérifié | CSV : 21 lignes, 0 erreur ; `speed.json` : 10 et 20 items sans erreur ; pytest : 44 passed | Vérifié |
| Habibi « supériorité sur un système commercial » | Retiré ; formulé comme résultats non reproduits | Source non vérifiée | Corrigé |
| F5-TTS RTF 0,15 | Attribué à la version 1 du préprint | arXiv v1 abstract ; v3 non confirmé | Partiel |
| Habibi : liste d'auteurs | Liste complète de 9 auteurs | arXiv 2601.13802 (soumis le 20 janv. 2026) | Vérifié |
| MMS : liste d'auteurs | Liste complète de 16 auteurs, pages et numéro JMLR | JMLR v25 n°97, p. 1–52 ; listing universitaire ; la page Meta omet 3 auteurs | À confirmer sur le PDF JMLR |
| ITU-T P.800 | Année 1996 conservée | ITU : édition 08/96 « in force », pas de révision publiée | Vérifié |
| DODa : 12 743 phrases, 9 h 46 min | Retiré du texte et du tableau | Non vérifié | Corrigé |
| Mode ACM : références/DOI/conférence | `\settopmatter{printacmref=false}` ; pas de DOI, ISBN ni conférence | `main.tex` | À vérifier sur Overleaf |
| Affiliation « Marrakech, Maroc » demandée par la mission | Non ajoutée : votre consigne précédente demandait de retirer la ville | `main.tex` | **Décision à confirmer** |
| Emails | Conservés tels que fournis | `main.tex` | **À confirmer par chaque auteur** |
| `[À VÉRIFIER]` | Retiré de `references.bib` et de `main.tex` | grep : aucune occurrence | Corrigé |
| Références : auteurs abrégés | Gardés « and others » quand la liste n'est pas vérifiée | voir section 2 | Ouvert |

## 2. Références restant à vérifier par un humain

Vérifiées sur le web ou dans le projet : MMS (JMLR, année, volume, numéro, pages), Habibi (9 auteurs), P.800 (édition en vigueur), F5-TTS (RTF version 1).

Non vérifiées ou listes abrégées :
- `shen2018tacotron2` : liste abrégée (« and others »).
- `ren2019fastspeech` : liste d'auteurs de mémoire, non confirmée en ligne.
- `kim2021vits` : liste d'auteurs de mémoire, non confirmée en ligne.
- `ao2022speecht5` : liste abrégée.
- `chen2024f5tts` : liste abrégée (« Chen, Yushen and others »).
- `benelallam2021dvoice` : auteurs et DOI Zenodo cités d'après le projet, non confirmés en ligne ; licence CC-BY-4.0 déclarée sur la carte Hugging Face, non confirmée sur Zenodo.
- `doda_audio_card` : carte consultée pour l'accès restreint seulement.
- `outchakoucht2021doda` : auteurs non confirmés en ligne.
- `pratap2024mms` : vérifier la liste complète sur le PDF JMLR (la page Meta omet trois auteurs).

## 3. Affirmations non vérifiées (à qualifier ou à retirer avant soumission)

- « lectures de textes religieux » pour MMS.
- Curriculum d'entraînement de Habibi et sa description.
- Comparaisons de qualité entre F5-TTS et E2-TTS.
- Données d'entraînement de SpeechT5 (non documentées localement).
- Licence et origine de DVOICE sur Zenodo, et caractère « humain » des enregistrements de chaque source.
- Mesures exploratoires non conservées dans les CSV : RTF de DarijaTTS 9,46–10,04 et RTF de Habibi 119 (phrase courte). Elles sont signalées comme telles dans le texte.
- Sous-corpus scratch : 45 187 lignes et 44 962 retenues (44,166 h) : repris des rapports, non recalculés.

## 4. Expériences manquantes

- Aucune mesure WER, CER ni MOS ; aucun classement perceptuel.
- Aucune ablation (protocole décrit comme travail futur seulement).
- Trois phrases par configuration : résultats indicatifs, sans intervalle de confiance ni test statistique.
- SpeechT5 : phrases latines différentes des phrases arabes ; RTF seulement, comparaison de qualité impossible.
- Pas de répétition sur plusieurs runs pour les modèles chargés à chaque requête.

## 5. Vérifications effectuées

- Accolades : équilibrées ; 20 environnements `\begin`/`\end` appariés.
- Étiquettes : aucune en double ; toutes les références `\ref` résolvent.
- Citations : toutes les clés citées existent dans `references.bib` ; aucune clé inutilisée.
- Images : les quatre fichiers PDF existent ; cinq tableaux, dont Table 5 (`tab:tests`), numérotés automatiquement.
- Recalcul de Tableau A et B depuis `metadata.csv` et `bench_*.csv` : valeurs concordantes.
- Tests : `pytest` 44/44 réussis (exécution précédente, aucun code modifié depuis).
- Aucune occurrence de `[À VÉRIFIER]`, de `Conference'17`, `Washington`, DOI `10.1145`, ISBN ou `exemple.org` dans `main.tex` ou `references.bib`.

## 6. Fichiers modifiés

- `paper/main.tex` : métadonnées ACM, corpus, traitement, modèles, protocole, résultats, discussion.
- `paper/references.bib` : auteurs Habibi et MMS complétés ; notes internes retirées ; année P.800 confirmée.
- `paper/make_figures.py` : limite d'axe explicite et assertion.
- `paper/figures/*.pdf` : régénérées (`rtf_models`, `latency_models`, `ram_models`, `duration_hist`).
- `paper/data/aggregate_models.csv` : régénéré, valeurs identiques.
- `paper/README.md` : instructions mises à jour.
- `paper/REVISION_REPORT.md` : ce fichier (nouveau).

Non modifiés : jeux de données, checkpoints, sauvegardes, `paper/data/bench_*.csv`, et tout projet ou document Overleaf hors de ce dossier.

## 7. Statut

**Non compilé. Non prêt à soumettre.** Restent à faire : compilation et contrôle visuel sur Overleaf ; confirmation des affiliations et emails ; vérification bibliographique listée en section 2 ; décision sur la ville dans l'affiliation ; traitement des points de la section 3.
