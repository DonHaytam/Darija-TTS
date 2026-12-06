# Article : laboratoire TTS darija marocain (version ACM sigconf)

## Compiler sur Overleaf

1. Créez un projet Overleaf vide (« New Project » → « Blank Project »).
2. Téléversez tout le contenu de ce dossier : `main.tex`, `references.bib`, `figures/`, `data/`.
   Vous pouvez aussi zipper le dossier `paper/` (sans `make_figures.py` si vous ne le voulez pas) et l'importer avec « Upload ».
3. Dans les paramètres du projet, réglez :
   - **Main document** : `main.tex`
   - **Compiler** : `pdfLaTeX`
4. Cliquez sur « Recompile ». La classe `acmart` est fournie par Overleaf.

## Contenu

- `main.tex` : article complet en français (`\documentclass[sigconf]{acmart}`).
- `references.bib` : bibliographie. Les listes d'auteurs abrégées (« and others ») et les points non vérifiés sont listés dans `REVISION_REPORT.md`.
- `REVISION_REPORT.md` : rapport de révision (problèmes, actions, preuves, statut).
- `figures/` : diagrammes et graphiques en PDF (générés par `make_figures.py`).
- `data/` : mesures brutes (`bench_main.csv`, `bench_darijatts.csv`), agrégat (`aggregate_models.csv`) et journaux.
- `make_figures.py` : régénère les figures et l'agrégat à partir de `data/` et du `metadata.csv` de la phase 1.

## Avant soumission

- Confirmer avec chaque auteur ses affiliations et adresses électroniques (`\author`, `\affiliation`, `\email`) ; celle d'Abderrahim est une adresse Gmail.
- Vérifier, dans la bibliographie, les listes d'auteurs abrégées (voir `REVISION_REPORT.md`).
- Vérifier sur Overleaf que l'en-tête ACM n'affiche aucun texte de conférence ou DOI factice.
- Le texte n'a été vérifié que statiquement : aucune compilation LaTeX n'a encore été faite sur ce dépôt.
