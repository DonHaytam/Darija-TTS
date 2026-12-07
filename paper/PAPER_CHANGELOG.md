# Journal des modifications de l'article — 6 décembre 2026

Fichier modifié : `paper/main.tex`. Sauvegarde : `paper/backup/main_before_audit_2026-12-06.tex`.
Détails et sources : voir `paper/PAPER_AUDIT_REPORT.md`.

## Chiffres corrigés

- Résumé, contributions, conclusion : « 4 297 clips retenus, environ 4,35 h » remplacé par « 4 352 clips conservés (4 297 valides, 55 signalés), 4,346 h ».
- Résumé : « 1 346 clips retenus » des partitions remplacé par « 1 385 clips (1 346 valides et 39 signalés) ».
- Causes de rejet : le clip rejeté du côté Tachelhiyt est un `placeholder_transcript`, et non un doublon. Les 24 doublons sont tous DVOICE.
- Fréquences d'échantillonnage : 2 317 + 2 035 = 4 352 clips conservés.
- Écart « 4 297 × 3,59 s = 4,29 h » : expliqué par la population (4 352 clips conservés, 4,346 h ÷ 4 352 ≈ 3,595 s). La mention « cause non identifiée » est retirée.
- Médianes MMS : 10 phrases, RTF 0,224 (valeur haute) contre 0,2175 (conventionnelle) et latence 0,885 contre 0,873 ; 20 phrases, RTF 0,209 (conforme) et latence 0,982 contre 0,9725 (convention non identifiée).
- Checkpoint du modèle A : 1,04 Go (1 038 074 163 octets).
- Phrase « une première série de DarijaTTS a été corrigée » : supprimée (non vérifiable).

## Sourçage et licences

- DVOICE CC-BY-4.0, Tachelhiyt-Darija MIT, DODa MIT (accès restreint), `ai-ssam/darija-tts-8400` « other » : vérifiés par API Hugging Face le 6 décembre 2026.
- `makiour/dvoice-Darija` : la fiche ne déclare aucune licence (le CC0-1.0 vient des manifestes uniquement).
- `anassdabaghi/tts_darija` : Apache-2.0 vérifié ; CC-BY-4.0 dans le corps de la fiche signalé, non revérifié.
- DODa : présent dans `configs/phase1.json`, absent de `dataset_stats.json`, présent dans v2.0.0 (4 597 lignes). Usage en phase 1 non établi.
- Modèle A : « 43 722 records » restauré avec sa source (`config.json` ligne 6) ; le jeu `darija_v2` n'est pas dans le projet local (`tts_final_v2` : 4 745 lignes). Écart documenté.

## Protocole et méthodes

- Textes MMS : l'échantillon mêle `anassdabaghi`, `darija-stt-mix` et, à 20 phrases, `Fahd1199/darija-tts`.
- Chauffe des modèles chargés en processus (MMS, DarijaTTS, SpeechT5) confirmée par `scripts/bench_models.py`.
- Environnement de SpeechT5 : signalé comme non journalisé ; le README indique `darijatts` (tableau des modèles).
- Matériel (CPU, RAM) : marqué à confirmer par les auteurs.

## Écoute exploratoire

- Mention « un seul auditeur » ajoutée au résumé, à la méthode, au tableau, à la discussion et à la conclusion.
- « jugé le plus naturel » reformulé en « selon les observations de l'unique auditeur » ou « jugé naturel », sans classement.

## Tests

- Source de chaque chiffre précisée : 44 (journal pytest), 21 (CSV de benchmark), 30 (deux `speed.json`), 51 au total.
- Échec du clone sans `models/` : rapporté par `RAPPORT_PROJET.md`, journal non conservé.

## LaTeX et mise en forme

- `\doi{...}` remplacé par `\url{https://doi.org/...}`.
- Tableau des modèles : colonne « Environnement » de SpeechT5 reformulée.
- Courriels des auteurs rétablis à la demande de l'auteur.
- Bibliographie inline conservée ; `paper/references.bib` n'est plus utilisé par `main.tex`.
- Compilation non effectuée : aucun moteur LaTeX installé.

## Non modifié

- Données, audio, poids de modèles, checkpoints, `reports/`, `bench_*.csv`, `speed.json` : aucun fichier touché.
- Références bibliographiques : auteurs et identifiants non revérifiés (pas d'accès web), donc inchangés.
