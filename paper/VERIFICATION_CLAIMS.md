# Traçabilité des affirmations de l'article

Chemins : `M` = métadonnées finales (`…\old_data\final_darija_tts\metadata\metadata.csv`, lecture seule) ; `B1` = `paper/data/bench_main.csv` ; `B2` = `paper/data/bench_darijatts.csv` ; `AGG` = `paper/data/aggregate_models.csv` ; `SPD10` / `SPD20` = `reports/eval_v4/zero_shot_mms/speed.json` / `reports/eval_v4/model_c_zero_shot/speed.json`.

| Affirmation de l'article | Fichier source | Valeur annoncée | Valeur vérifiée | Statut |
|---|---|---|---|---|
| 4 297 clips retenus | M (lignes `pass`) | 4 297 | 4 297 | Vérifié |
| 4,301 h | M (somme des durées) | 4,301 h | 4,301 h (3,298 + 1,003) | Vérifié |
| DVOICE 2 951 clips | M | 2 951 | 2 951, split `unassigned` | Vérifié |
| DVOICE 3,298 h | M | 3,298 h | 3,298 h | Vérifié |
| Tachelhiyt 1 346 clips | M | 1 346 | 1 346 | Vérifié |
| Tachelhiyt 1,003 h | M | 1,003 h | 1,003 h | Vérifié |
| 25 locuteurs Tachelhiyt | M (`speaker_id`) | 25 | 25 (13 + 5 + 7), aucun chevauchement | Vérifié |
| Train 1 076 / val 131 / test 139 | M (`split`) | 1 076 / 131 / 139 | identique | Vérifié |
| Durées 0,808 / 0,103 / 0,091 h | M | idem | idem (somme 1,002 h, arrondi) | Vérifié |
| 1 106/135/144 dans `dataset_stats.md` | `reports/dataset_stats.md` l. 19–21 | 1 106/135/144 | identique, inclut 39 signalés (= 1 385 lignes) | Vérifié, origine expliquée |
| 181 rejetés / 78 signalés | `reports/dataset_stats.md` l. 11 | attribués au côté darija (erreur corrigée) | appartiennent au côté **zgh**, non utilisé | Corrigé |
| 4,346 h (rapport) | `reports/dataset_stats.md` | non annoncé | inclut les signalés | Écart expliqué |
| 55 signalés, 25 rejetés | `review.csv`, `rejected.csv` | 55 / 25 | 55 (39 + 16) / 25 (24 + 1) | Vérifié |
| 24 doublons DVOICE rejetés | `rejected.csv` | 24 | 24 `duplicate_audio_of` | Vérifié |
| 16 `no_letters` DVOICE | `review.csv` | 16 | 16 | Vérifié |
| 39 `clipping` Tachelhiyt | `review.csv` | 39 | 39 | Vérifié |
| Scratch : 45 187 lignes, 44 962 retenues, 44,166 h | `reports/scratch_v2/dataset_stats.json` | idem | idem | Vérifié |
| 7 configurations, 21 générations | `B1` + `B2` | 7 × 3 = 21 | 21 lignes, 0 erreur | Vérifié |
| MMS-ara RTF 0,252 / latence 1,42 s / RAM 467 Mo | `AGG` | idem | 0,252 / 1,417 / 467,1 | Vérifié |
| DarijaTTS RTF 12,85 / latence 29,84 s / RAM 2 561 Mo | `AGG` | idem | 12,845 / 29,842 / 2 561,2 | Vérifié |
| SpeechT5 voix 1 : 0,865 / 2,60 s / 1 094 Mo | `AGG` | idem | 0,865 / 2,595 / 1 094,1 | Vérifié |
| SpeechT5 voix 2 : 0,666 / 1,56 s / 1 123 Mo | `AGG` | idem | 0,666 / 1,556 / 1 122,6 | Vérifié |
| SpeechT5 voix 3 : 0,824 / 2,35 s / 1 138 Mo | `AGG` | idem | 0,824 / 2,347 / 1 137,8 | Vérifié |
| Modèle A : 7,10 / 19,37 s / 2 708 Mo | `AGG` | idem | 7,097 / 19,367 / 2 707,9 | Vérifié |
| Habibi MAR : 43,65 / 164,21 s / 3 390 Mo | `AGG` | idem | 43,654 / 164,209 / 3 390,0 | Vérifié |
| RTF = latence / durée | `B1`, `B2` | — | écart maximal < 0,005 | Vérifié |
| MMS complémentaire 10 phrases : 40,7 s, RTF 0,224, latence 0,885 s | `SPD10` | idem | 40,69 s ; 0,224 ; 0,885 (valeur haute) ; médiane statistique 0,873 | Vérifié (convention déclarée) |
| MMS complémentaire 20 phrases : 86,4 s, RTF 0,209, latence 0,982 s | `SPD20` | idem | 86,4 s ; 0,209 ; 0,982 ; médiane statistique 0,9725 | Vérifié (convention déclarée) |
| Plage RTF MMS 0,183–0,297 (10) et 0,191–0,296 (20) | `SPD10`, `SPD20` | idem | 0,183–0,297 ; 0,191–0,296 | Vérifié |
| Médiane standard 10 phrases = 0,217 | `SPD10` | 0,217 | 0,217 | Vérifié |
| 44 tests unitaires réussis | `pytest tests` | 44 / 44 | 44 passed | Vérifié (exécution de cette session) |
| 51 générations au total | `B1`, `B2`, `SPD10`, `SPD20` | 21 + 30 = 51 | 21 + 30 ; 0 erreur | Vérifié |
| Modèle A entraîné sur `darija_v2` (43 722 enregistrements) | `models/model-a-vits-scratch/config.json` | 43 722 | `run_description` : « Darija V2 full (43,722 records) » | Vérifié dans la config ; jeu absent localement |
| SpeechT5 : données d'entraînement | `models/speecht5-darija/` | non documenté | aucune référence aux données | Non vérifiable |
| Habibi : environ 3 Go de RAM libre | `README.md` racine | 3 Go | « about 3 GB free RAM » | Vérifié (source du projet) |
| DarijaTTS en bf16 | `tools/tts_test_gui.py` l. 163 | bf16 | `dtype=torch.bfloat16` | Vérifié |
| 4 threads PyTorch | `tools/tts_test_gui.py` l. 151 | 4 | `torch.set_num_threads(4)` | Vérifié |
| Gemini 3.1 Flash TTS, 8 400 clips, 20,7 h | `reports/source_discovery.md` l. 27 | idem | idem ; synthétique, exclu | Vérifié (inventaire du projet) |
| DVOICE CC-BY-4.0 | `outputs/reports/license_audit.csv` | CC-BY-4.0 | déclaré ; `LICENSE_VERIFIED` (dépôt) ; Zenodo non vérifié | Partiel |
| Tachelhiyt MIT, licence incertaine | `outputs/reports/license_audit.csv` | MIT | MIT déclaré ; `LICENSE_UNCLEAR` | Vérifié |
| DODa : 12 743 phrases, 9 h 46 | — | retiré | non vérifié | Retiré |
| DODa : accès conditionné, licence « MIT » API non confirmée | `outputs/reports/license_audit.csv` | — | `ACCESS_REVIEW_REQUIRED` | Vérifié |
| MMS : JMLR 2024, vol. 25, n° 97, pp. 1–52 | web (JMLR) | idem | idem | Vérifié |
| MMS : 16 auteurs | web (fiche universitaire ; Meta en omet 3) | liste | liste complète à confirmer | Partiel |
| Habibi : 9 auteurs, arXiv 2601.13802 | web (arXiv) | idem | idem | Vérifié |
| ITU-T P.800 : 1996 | web (ITU, 08/96 en vigueur) | 1996 | 1996 | Vérifié |
| F5-TTS : RTF 0,15 | web (arXiv v1, résumé) | 0,15 | 0,15 en v1 ; non confirmé en v3 | Partiel |
| Tacotron 2, FastSpeech, VITS, SpeechT5, DVOICE DOI, DODa auteurs | — | listes | non vérifiées en ligne | Non vérifié |
| Aucune valeur WER, CER, MOS | `paper/main.tex` | aucune | aucune | Vérifié |
