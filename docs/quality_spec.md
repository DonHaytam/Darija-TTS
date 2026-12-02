# Spécification du contrôle qualité

Implémentation : `src/darija_tts/audio/quality.py`.
Seuils : `configs/default.yaml` → section `audio`.

---

## 1. Format de sortie commun

| Paramètre | Valeur | Raison |
|---|---|---|
| Format | WAV PCM | non compressé, requis par la plupart des modèles TTS |
| Canaux | mono | la plupart des modèles mono-entraînés ; le stéréo n'apporte rien pour la parole |
| Fréquence | 22 050 Hz | compromis qualité/taille ; 16 kHz si le modèle l'exige |
| Profondeur | 16 bits | suffisant, divise la taille par 2 vs 24 bits |
| Normalisation | RMS −20 dBFS, plafond crête −1 dBFS | homogénéise les niveaux entre sessions |
| Trim | silences de début/fin (seuil −40 dBFS, marge 50 ms) | réduit les tokens silencieux |

Le format cible est **paramétrable** : si le modèle TTS choisi travaille en
24 kHz ou en 48 kHz, il suffit de modifier `audio.target_sample_rate` et de
relancer `process-audio`.

---

## 2. Contrôles

### 2.1 Intégrité

| Contrôle | Méthode | Seuil | Action |
|---|---|---|---|
| Fichier corrompu | échec de lecture | — | `block` → `drop` |
| Audio vide | 0 échantillon | — | `block` → `drop` |

### 2.2 Durée

| Contrôle | Seuil | Action |
|---|---|---|
| Trop court | < 0.6 s | `error` → `drop` (une syllabe isolée n'apporte rien) |
| Trop long | > 20 s | `warn` → `flag` (découper ou vérifier l'alignement) |

La durée est aussi confrontée au texte (voir §4).

### 2.3 Niveaux

| Contrôle | Seuil | Action |
|---|---|---|
| RMS trop bas | < −34 dBFS | `warn` → normalisation automatique |
| RMS trop haut | > −8 dBFS | `warn` → normalisation automatique |
| Crête | ≥ −0.1 dBFS | `warn` |

### 2.4 Clipping

Fraction d'échantillons avec `|x| ≥ 0.999`.
Seuil : 0.5 % → `error` → `drop`.
Un fichier fortement écrêté est inexploitable pour l'entraînement (le
modèle apprend la distorsion).

### 2.5 Silence

Trames de 25 ms, saut de 10 ms ; une trame est « silencieuse » si son RMS est
< −40 dBFS. Ratio de trames silencieuses > 45 % → `warn` → `flag`.
Un silence long au milieu d'une phrase trahit souvent un **problème
d'alignement** (le locuteur a sauté une phrase) ou une coupure de montage.

### 2.6 Bruit de fond et SNR

Estimation par percentiles sur les RMS de trames :
* bruit de fond = 10ᵉ centile ;
* niveau de parole = 90ᵉ centile ;
* **SNR = niveau de parole − bruit de fond**.

SNR < 12 dB → `error` → `drop`.
C'est le seuil le plus discriminant en pratique : une capture faite dans une
pièce bruyante est irrécupérable sans traitement lourd (le bruit appris par
le modèle devient un artefact de synthèse).

### 2.7 Offset DC

Moyenne du signal > 0.02 en valeur absolue → `warn`.

### 2.8 Stéréo

Corrélation gauche/droite enregistrée dans `stereo_correlation` (métrique
d'information, pas un filtre).

---

## 3. Score composite

```
score = 100 − 6×(warn) − 18×(error) − 40×(block)
```

| Score | `audio_quality` |
|---|---|
| ≥ 85 | `excellent` |
| ≥ 70 | `good` |
| ≥ 50 | `fair` |
| < 50 | `poor` |

`poor` ⇒ `drop` au stade `filter`.

---

## 4. Plausibilité de la durée par rapport au texte

Signal indépendant de la qualité du signal : il vérifie la **cohérence
texte/audio**.

```
débit = nombre_de_caractères / durée_audio   (car/s)
```

| Débit | Interprétation |
|---|---|
| < 1.8 | texte trop long pour l'audio, ou phrase artificiellement rallongée |
| 1.8 – 12 | plausible pour la darija |
| > 12 | texte tronqué, ou audio trop court |

Référence mesurée : ~4.2 car/s en darija lue à vitesse naturelle
(configurable : `alignment.chars_per_second`).

---

## 5. Aller-retour ASR

L'ASR retranscrit l'audio ; le résultat est comparé au texte de référence.

| Métrique | Définition | Seuil |
|---|---|---|
| Jaccard (jetons) | `|R ∩ H| / |R ∪ H|` | ≥ 0.45 |
| WER approché | `(manquants + en trop) / |R|` | informatif |
| Ratio de mots en trop | `|H \ R| / |H|` | > 0.35 → `extra_words` |

Signaux interprétés :

* Jaccard < seuil → `transcription_mismatch` : le texte ne correspond pas à
  l'audio (mauvais prompt, mauvaise prononciation, fichier mal associé) ;
* mots en trop → la transcription contient des mots **non prononcés** dans la
  référence (hallucination ASR ou texte obsolète) ;
* mots manquants → l'audio contient du contenu absent du texte (phrase
  incomplète).

---

## 6. Répétitions

* un même mot apparaît plus de `max_token_repetition` (3) fois → `possible_repetition` ;
* une bigramme répétée plus de 4 fois → `possible_repetition`.

Utile pour détecter les prompts répétés mécaniquement ou les fichiers audio
en boucle.

---

## 7. Tableau de bord qualité

`reports/quality_report.csv` — une ligne par contrôle :

```
id, stage, check, severity, value, threshold, message, auto_action, needs_human_review
```

`stage` ∈ {`audio_quality`, `alignment`}.
`severity` ∈ {`info`, `warn`, `error`, `block`}.
`auto_action` ∈ {`keep`, `flag`, `drop`, `review`}.

---

## 8. Revue humaine

`reports/review_queue.csv` est alimenté par les drapeaux suivants :

`audio_without_text`, `text_without_audio`, `transcription_mismatch`,
`possible_repetition`, `duration_outlier`, `low_snr`, `high_silence_ratio`,
`near_duplicate`, `similar_across_splits`, `arabizi_low_confidence`,
`mixed_script`.

La file est triée par `issue_count` décroissant puis `priority`
(`high` ≥ 3 problèmes, `medium` = 2, `low` = 1). Le relecteur renseigne
`review_status` (`accepted` / `rejected` / `fixed`) et `review_notes`, puis
`apply-review` applique les décisions (suppression ou correction du texte).
