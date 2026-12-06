# Audit de l'article (paper/main.tex) — 6 décembre 2026

Sauvegarde avant modification : `paper/backup/main_before_audit_2026-12-06.tex` (version du dépôt, avant cet audit).
Le texte collé dans la demande (avec courriels réels et bibliographie inline) a servi de base de réécriture ; il n'est pas dans le dépôt.

## 1. Contradictions et erreurs détectées

| # | Énoncé original | Source vérifiée (fichier, champ) | Résultat vérifié | Correction | Statut |
|---|---|---|---|---|---|
| 1 | « 4 297 clips retenus, environ 4,35 h » (résumé, contributions) | `reports/dataset_stats.json` : `hours_kept` 4.346 ; `reports/dataset_stats.md` ligne « Hours are summed duration_s of kept rows (pass + flagged) » | 4,346 h porte sur 4 352 clips conservés (4 297 valides + 55 signalés) | 4 352 clips conservés, 4,346 h | Erreur confirmée, corrigée |
| 2 | « 4 297 clips de 3,59 s donnent environ 4,29 h » ; cause « non identifiée » | `reports/dataset_stats.md` ligne Audio : moyenne 3,59 s ; `hours_kept` 4.346 | 4,346 h × 3 600 / 4 352 = 3,595 s, soit 3,59 s arrondi. La moyenne et le total portent sur la même population (4 352 clips). Le calcul de 4,29 h mélangeait les 4 297 valides avec une moyenne calculée sur 4 352 | Écart expliqué : population différente. Le texte indique que les durées n'ont pas été recalculées depuis l'audio (absent localement) | Incohérence résolue par la population |
| 3 | « 1 346 clips retenus associés à 25 locuteurs » (résumé) | `dataset_stats.json` `by_split` : 1106 + 135 + 144 = 1 385 | Les partitions incluent les 39 clips signalés | 1 385 lignes (1 346 valides + 39 signalés) | Confirmée, corrigée |
| 4 | Causes de rejet : « duplicate_audio_of : 24 clips rejetés pour DVOICE et un pour Tachelhiyt-Darija » | `dataset_stats.json` `by_source` : Tachelhiyt-Darija rejected = 1 ; reason `placeholder_transcript` = 1 ; `duplicate_audio_of` = 24 (tous DVOICE) | Le clip rejeté côté Tachelhiyt est un `placeholder_transcript`, pas un doublon | Corrigé | Erreur confirmée |
| 5 | Fréquences d'échantillonnage « pour 2 317 lignes / 2 035 lignes » | `dataset_stats.md` Audio : 2 317 + 2 035 | 4 352 = clips conservés (et non 4 377 lignes) | Précisé « clips conservés » | Précision |
| 6 | Modèle A « 43 722 enregistrements » : d'abord indiqué comme erroné dans la note de l'audit précédent | `models/model-a-vits-scratch/config.json` ligne 6 `run_description` : « VITS from scratch on Darija V2 full (43,722 records) » ; ligne 261 `dataset_name` : `darija_v2` | Le chiffre existe dans la configuration. Le jeu `darija_v2` n'est pas présent localement. `tts_final_v2/dataset.csv` compte 4 745 lignes (4 597 DODa + 148 DVOICE) | Chiffre restauré avec sa source ; écart avec le jeu local signalé comme non résolu | Inconsistance non résolue (à documenter) |
| 7 | DODa « n'entre pas dans les statistiques de phase 1 », usage non précisé | `configs/phase1.json` liste `doda_audio` ; `dataset_stats.json` ne contient aucune entrée DODa ; `tts_final_v2/dataset.csv` : 4 597 lignes DODa | Présent dans la configuration, absent des statistiques, présent dans v2.0.0 | Formulation précisée ; usage en phase 1 non établi | Inconsistance documentée |
| 8 | Licence de la source DVOICE des manifestes (CC0-1.0, `makiour/dvoice-Darija`) | API Hugging Face `makiour/dvoice-Darija` : `cardData.license` = None (aucune licence) | Le CC0-1.0 du manifeste n'est pas déclaré sur la fiche | Précisé : « la fiche ne déclare aucune licence » | Erreur de sourçage corrigée ; conflit reste ouvert |
| 9 | Licence `atlasia/DODa-audio-dataset` MIT, accès restreint | API HF : `mit`, `gated: auto` | Vérifié | Formulé comme « déclarée et vérifiée via l'API » ; droit d'usage des enregistrements non confirmé | Confirmée |
| 10 | DVOICE CC-BY-4.0 | API HF `BrunoHays/DVOICEv1.1-Darija` : `cc-by-4.0` ; `configs/phase1.json` | Vérifié. Zenodo non confirmé | Inchangé, statut précisé | Confirmée |
| 11 | Tachelhiyt-Darija MIT | API HF `NoureddineMOR/tachelhiyt-darija` : `mit` ; `phase1.json` | Vérifié. Droits sur les enregistrements sources non établis | Inchangé, précisé | Confirmée |
| 12 | `anassdabaghi/tts_darija` : « Apache-2.0 et CC-BY-4.0 » | API HF : `apache-2.0` ; mention CC-BY-4.0 dans le corps de la fiche selon `DATA_LICENSE_AND_CONSENT.md` | Apache-2.0 vérifié ; CC-BY-4.0 dans le corps non revérifié dans cet audit | Formulation qualifiée | Partiellement vérifiée |
| 13 | `ai-ssam/darija-tts-8400` licence « other » | API HF : `other` | Vérifié | Inchangé, date ajoutée | Confirmée |
| 14 | Échantillon MMS « du corpus anassdabaghi/tts_darija » | `speed.json` (10 phrases) : identifiants `anass_tts_darija-*` et `darija_stt_mix-*` ; (20 phrases) : plus `fahd_darija_tts-*` | L'échantillon mêle plusieurs sources | Corrigé : sources listées | Erreur confirmée |
| 15 | MMS 10 phrases : RTF médian 0,224 présenté comme médiane | `speed.json` items : 10 RTF triés, valeurs centrales 0,211 et 0,224 | Médiane conventionnelle 0,2175 ; 0,224 = valeur haute des deux centrales | Les deux valeurs sont données, la convention est expliquée | Confirmée (convention) |
| 16 | MMS 10 phrases : latence médiane 0,885 | `speed.json` latences | Médiane conventionnelle 0,873 ; 0,885 = valeur haute | Donnée avec la médiane conventionnelle | Confirmée (convention) |
| 17 | MMS 20 phrases : RTF 0,209 et latence 0,982 | `speed.json` (n=20) | RTF : 0,209 = médiane conventionnelle ; latence : enregistrée 0,982 contre conventionnelle 0,9725 | Écart documenté, convention non identifiée | Inconsistance non résolue |
| 18 | « Le pipeline vérifie la partition par locuteur » | `dataset_stats.md` « Speaker-leak check … 0 violations » (rapporté par le pipeline) | Rapporté, non rejoué | Formulé comme contrôle rapporté, non rejoué | Non vérifié directement |
| 19 | Benchmark : « premier appel de chauffe pour MMS, DarijaTTS, SpeechT5 » | `scripts/bench_models.py` ligne 28 `IN_PROCESS` = mms-ara, darija-500m, speecht5-voix1/2/3 ; ligne 86 warm-up ; ligne 72 `sleep(0.05)` | Vérifié | Inchangé | Confirmée |
| 20 | Environnement de SpeechT5 « Python principal » | README : `envs\darijatts` ; `bench_main.log` ne journalise pas l'exécutable ; versions non relevées | Contradiction README / article | Table : environnement non journalisé, README indique `darijatts` | Inconsistance non résolue |
| 21 | Checkpoint Model A « 1 Go » | `models/model-a-vits-scratch/checkpoint_6000.pth` : 1 038 074 163 octets | 1,04 Go | Corrigé | Précision |
| 22 | Versions MMS (torch 2.12 ; transformers 4.45.2) et DarijaTTS (torch 2.12 ; transformers 4.46.3) | `python -c` dans l'environnement principal (torch 2.12.0+cpu, transformers 4.45.2) et `envs\darijatts` (torch 2.12.0+cpu, transformers 4.46.3) | Vérifié | Inchangé | Confirmée |
| 23 | Tableau benchmark (générations, audio total, RTF, latence, RAM, langue) | `paper/data/bench_main.csv`, `bench_darijatts.csv`, `aggregate_models.csv` | Médianes recalculées sur les lignes (n=3) : concordent avec le tableau ; RAM max concordante ; toutes les générations `ok` | Inchangé, vérification ajoutée au texte | Confirmée |
| 24 | « Premier appel … une première série de DarijaTTS a été corrigée » | Aucun fichier de cette série conservé | Non vérifiable | Phrase supprimée | Affirmation non vérifiable retirée |
| 25 | Écoute : « jugé le plus naturel », « Habibi jugé le plus naturel » | Listening notes (un seul auditeur, non aveugle) | Un seul auditeur | Formulations neutres : « selon les observations de l'unique auditeur » ; un seul auditeur mentionné au résumé, méthode, tableau, discussion, conclusion | Formulation corrigée |
| 26 | Tests : 44/44, 21/21, 30/30, 51/51 | `pytest` : journal de session « 44 passed » ; 21 = 18 lignes de `bench_main.csv` + 3 de `bench_darijatts.csv` ; 30 = 10 + 20 `speed.json` | Vérifié | Source de chaque chiffre précisée | Confirmée |
| 27 | Deux échecs d'import sur un clone sans `models/` | `RAPPORT_PROJET.md` section 17 et `README.md` | Rapporté ; aucun journal conservé | Précisé « journal non conservé » | Partiellement vérifiée |
| 28 | Durée moyenne (3,59 s) absente du JSON | Présente dans `dataset_stats.md` seulement | Source précisée | Source citée dans le texte | Précision |
| 29 | Figures `rtf_models.pdf`, `latency_models.pdf`, `ram_models.pdf` | `paper/figures/` contient les trois fichiers | Présentes | Inchangé (inclusion protégée) | Confirmée |
| 30 | Limites : « métadonnées finales (tts_final, tts_final_v2) ne correspondent pas à la phase 1 » | `tts_final_v2/dataset.csv` (4 745 lignes), `data/processed/metadata.csv` (5 473 lignes, doda 5 266 / dvoice 174 / adiren7 33) | Confirmé qu'elles ne sont pas le jeu phase 1 (4 352 clips) | `metadata.csv` ajouté à la liste | Confirmée |
| 31 | Corpus exploratoire : 45 187 lignes, 44 962 conservées, 44,166 h | `reports/scratch_v2/dataset_stats.json` : `rows_total` 45 187 ; pass 44 756 ; flagged 206 ; rejected 225 ; `hours_kept` 44.166 | Vérifié | Détail des statuts ajouté | Confirmée |
| 32 | Quatre sources du corpus exploratoire | `scratch_v2/dataset_stats.json` `by_source` : anass_tts_darija, darija_stt_mix, fahd_darija_tts, snousnou_darija_asr | Quatre sources confirmées | Inchangé | Confirmée |
| 33 | Matériel (Core i5-1135G7, 7,8 Go RAM) | Non journalisé dans le dépôt ; OS vérifié (Windows 11 Home 10.0.26300) | CPU et RAM non vérifiés | Marqué « à confirmer par les auteurs » | Non vérifiable ici |
| 34 | Références bibliographiques (Tacotron 2, FastSpeech, VITS, SpeechT5, F5-TTS, Habibi, DODa arXiv, MMS, P.800) | Pas d'accès web dans cet audit | Auteurs et identifiants arXiv non revérifiés | Non modifiés ; signalés | Non vérifié |
| 35 | Clé `itu` : année 1996 (P.800, 08/96) | Entrée inline | Cohérent avec la fiche | Inchangé | Confirmée |

## 2. Problèmes de LaTeX et de mise en forme

- `\doi{...}` remplacé par `\url{https://doi.org/...}` (commande non garantie hors `acmart`).
- Aucune clé de citation manquante, aucune référence non définie, environnements équilibrés (33/33), aucun courriel réel dans le fichier (vérifié par script).
- Les figures utilisent `\safeincludegraphics` : une figure absente est remplacée par un encadré, il n'y a donc pas d'échec de compilation.
- Les colonnes de tableaux (`L`, `C`, `Y`) et les `\texttt` avec `_` sont échappés.
- **Compilation non effectuée** : aucun moteur LaTeX (pdflatex, lualatex, latexmk) n'est installé sur cette machine. Il faut compiler sur Overleaf ou avec une installation TeX.

## 3. Problèmes non résolus (décisions ou données nécessaires)

1. **Jeu `darija_v2` du modèle A** : la configuration annonce 43 722 enregistrements ; le jeu n'est pas dans le projet ; `tts_final_v2` en compte 4 745. Il faut retrouver le jeu d'entraînement ou corriger la configuration.
2. **Convention de latence MMS à 20 phrases** : 0,982 enregistré contre 0,9725 conventionnel. Cause à identifier dans `speed.json` source ou dans le script qui l'a produit.
3. **Environnement de SpeechT5** : README (`darijatts`) contre article (« Python principal ») ; versions à relever.
4. **Conflit DVOICE** : CC-BY-4.0 (carte `BrunoHays`, phase 1) contre manifeste CC0-1.0 (`makiour`, sans licence sur la fiche).
5. **`anassdabaghi/tts_darija`** : Apache-2.0 (API) contre CC-BY-4.0 (corps de fiche, non revérifié) ; droits sur les vidéos YouTube non établis.
6. **DODa en phase 1** : présent dans `phase1.json`, absent de `dataset_stats.json`. Est-il traité ?
7. **Vérification de la partition par locuteur** : à rejouer sur les fichiers de phase 1.
8. **Matériel** : confirmer le CPU et la RAM (non journalisés).
9. **Références** : vérifier les auteurs complets (`et al.`) et l'identifiant arXiv de Habibi et de DODa.
10. **Courriels des auteurs** : rétablis à la demande de l'auteur (version du 6 décembre 2026).
11. **Compilation LaTeX** : à faire.

## 4. Vérification finale

| Domaine | Statut |
|---|---|
| Statistiques du corpus (4 377 / 4 297 / 55 / 25 ; 1 385 ; 4,346 h ; 3,59 s) | Vérifiées (population précisée) ; durées non recalculées depuis l'audio |
| Statistiques du benchmark (Tableau 5) | Vérifiées par recalcul sur CSV |
| Médianes MMS (10 et 20 phrases) | Vérifiées ; convention documentée ; latence à 20 phrases non résolue |
| Tests (44, 21, 30, 51) | Vérifiés, sauf le clone sans `models/` (journal absent) |
| Écoute exploratoire | Reformulée pour un seul auditeur |
| Licences | Vérifiées par API Hugging Face le 6 décembre 2026, sauf le corps de la fiche `anassdabaghi` et le statut Zenodo |
| Références | Non revérifiées (pas d'accès web) |
| Compilation LaTeX | Non effectuée (aucun moteur installé) |
| Fichiers d'expérience | Non modifiés (aucun fichier `reports/`, `bench_*.csv`, `speed.json`, `models/` touché) |
| Sauvegarde | `paper/backup/main_before_audit_2026-12-06.tex` |

Fichiers créés ou modifiés :
- modifié : `paper/main.tex`
- créé : `paper/PAPER_AUDIT_REPORT.md`, `paper/PAPER_CHANGELOG.md`, `paper/backup/main_before_audit_2026-12-06.tex`
- inchangé mais désormais non utilisé par `main.tex` : `paper/references.bib` (la bibliographie est inline). À supprimer si vous le souhaitez.
