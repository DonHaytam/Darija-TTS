# Journal des modifications de l'article

Session d'audit scientifique. Aucune donnée, aucun backup, aucun checkpoint, aucun fichier audio, aucun projet Overleaf, aucun dépôt GitHub n'a été modifié. Aucune expérience n'a été lancée (sauf la régénération des figures à partir des CSV existants).

## Corrections de fond (`main.tex`)

1. **Corpus** : « corpus d'entraînement » → « corpus préparé en vue de l'entraînement et de l'expérimentation ». Les 2 951 clips DVOICE sont dits non partitionnés, sans trace d'entraînement.
2. **Modèle A** : indiqué comme entraîné sur `darija_v2` (43 722 enregistrements, selon sa configuration), jeu absent du projet local.
3. **SpeechT5** : provenance des données d'entraînement déclarée non documentée localement.
4. **Durées par partition** : ajoutées au tableau du corpus (0,808 / 0,103 / 0,091 h).
5. **Motifs de contrôle** : remplacés par les motifs observés (`clipping`, `no_letters`, `duplicate_audio_of`, `placeholder_transcript`).
6. **Côté zgh** : les chiffres 181 rejetés / 78 signalés étaient attribués au côté darija ; ils appartiennent au côté tachelhiyt, non utilisé. Corrigé et précisé.
7. **Écart de partition** : expliqué (le rapport inclut les 39 clips signalés ; 1 385 = 1 346 + 39).
8. **Normalisation** : SpeechT5 — remplacement des chiffres selon la table `digit_map` de `normalisation.json`, au lieu d'une affirmation non vérifiée (minuscules, accents). MMS — traitement des caractères hors vocabulaire déclaré non vérifié.
9. **Modèles** : DarijaTTS en bf16 (vérifié dans le code) ; Habibi : pic mesuré 3,39 Go et exigence du projet ; Modèle A : données d'entraînement ajoutées.
10. **Protocole** : environnements, versions, sous-processus, mesure de mémoire et threads détaillés ; écarts déclarés non contrôlés.
11. **Mesures exploratoires** (DarijaTTS 9,46–10,04 ; Habibi 119) : marquées comme non conservées dans les CSV.
12. **Discussion** : « utilisables en temps réel » remplacé par « RTF inférieur à 1 sur cet échantillon », avec la mise en garde que cela ne qualifie que le coût de calcul.
13. **DODa** : retrait de « 12 743 phrases, 9 h 46 » ; statut « conditionné (gated) », carte illisible sans connexion, licence API non confirmée.
14. **Gemini** : « Gemini TTS » → « Gemini 3.1 Flash TTS », selon l'inventaire des sources.
15. **F5-TTS** : RTF 0,15 attribué à la version 1 du préprint.
16. **Habibi** : affirmation de supériorité sur un système commercial retirée ; résultats présentés comme non reproduits.

Corrections antérieures de la même série (déjà présentes) : affiliation, emails, ACM sans référence ni DOI/ISBN, figures d'axes, tableaux `tabularx`, références Habibi et MMS.

## Format ACM

- `\settopmatter{printacmref=false}` : pas de bloc de référence ACM, donc pas de texte de conférence, DOI ou ISBN fictif.
- Vérification : aucune occurrence de `July`, `ISBN`, `10.1145`, `Washington`, `Conference'`, `nnnnnnn`, `exemple.org`, `compléter` dans `main.tex` ni `references.bib`.

## Bibliographie (`references.bib`)

- `pratap2024mms` : liste complète (16 auteurs, source universitaire), JMLR vol. 25, n° 97, pp. 1–52, URL JMLR ; **liste à confirmer sur le PDF**.
- `chen2026habibi` : 9 auteurs (arXiv 2601.13802, 2026).
- `itu2016p800` : édition 08/96, en vigueur, année 1996 (clé non renommée).
- `doda_audio_card` : note « accès conditionné » et licence non confirmée.
- Notes internes et mentions `[À VÉRIFIER]` retirées.
- Listes restées abrégées (« and others ») : Tacotron 2, SpeechT5, F5-TTS ; et entrées non vérifiées : FastSpeech, VITS, DVOICE, DODa, Outchakoucht.

## Figures

- `paper/make_figures.py` : limite d'axe explicite `0 → 1,2 × max` et assertion qu'aucune barre n'est coupée.
- Régénération depuis `paper/data/bench_*.csv` et les métadonnées finales (lecture seule).
- Figures régénérées : `rtf_models.pdf`, `latency_models.pdf`, `ram_models.pdf`, `duration_hist.pdf`. Valeurs identiques à `aggregate_models.csv`.
- Non vérifié visuellement : à contrôler sur Overleaf.

## Fichiers créés

- `paper/AUDIT_SCIENTIFIQUE.md`
- `paper/VERIFICATION_CLAIMS.md`
- `paper/CHANGELOG_PAPER.md`

## Fichiers modifiés

- `paper/main.tex`
- `paper/references.bib`
- `paper/make_figures.py` (session précédente, relu)
- `paper/figures/*.pdf` (régénérés)
- `paper/data/aggregate_models.csv` (régénéré, valeurs identiques)
- `paper/README.md` (références aux rapports)

## Points non modifiés volontairement

- Aucun chiffre expérimental, aucun CSV de benchmark.
- Pas de WER, CER ni MOS.
- Pas d'ablation (travail futur).
- Pas de changement d'affiliation : la ville reste retirée, conformément à la consigne précédente.
