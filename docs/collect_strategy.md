# Stratégie de collecte — darija marocaine

Document de référence pour la collecte multi-source. Objectif : construire un
corpus TTS **naturel**, **traçable** et **diversifié**, en maximisant la
quantité de parole humaine authentique sous contrainte de licences.

---

## 1. Principes directeurs

1. **La parole humaine est le cœur.** Un corpus public de darija existe
   (voir §3), mais il est soit transcrit de l'anglais (donc non naturel),
   ou extrait de l'audio de TV/podcasts (donc non redistribuable), ou
   synthétique. Aucun ne remplace un corpus de locuteurs marocains.
2. **Aucune redistribution sans licence explicite.** Chaque échantillon
   porte `license`, `license_url`, `source_url`, `license_verified`.
   Les datasets non commerciaux (`CC-BY-NC*`) sont **interdits** dans un
   livrable commercial ou dans un export destiné à l'entraînement public.
3. **Provenance au niveau de l'échantillon**, pas du lot. On sait toujours
   d'où vient chaque fichier, dans quel fichier source, à quelle ligne.
4. **Le web alimente le texte, pas l'audio** (sauf licence explicite). Le
   scraping sert à construire la banque de prompts et à mesurer la diversité
   lexicale, pas à fabriquer un corpus vocal.
5. **La darija n'est pas de l'arabe standard.** Toute phrase source doit être
   validée par un locuteur natif. Les traductions littérales du français
   sont explicitement rejetées (`resources/seed_prompts.csv` en est
   l'illustration : phrases écrites, pas traduites).

---

## 2. Enregistrements humains

### 2.1 Plan de recrutement

| Critère | Cible | Détail |
|---|---|---|
| Nombre de locuteurs | 12 – 20 | au moins 6 F et 6 M |
| Tranches d'âge | 18-24, 25-34, 35-44, 45-54, 55+ | au moins une voix âgée par tranche |
| Régions | Casablanca, Rabat, Marrakech, Fès, Tanger, Agadir, Meknès, Oujda, Marrakech rural | la darija varie fortement (rural vs urbain, žeɣ vs arabe) |
| Voix | normale, grave, aiguë, rauque, claire | + voix « telephone » (bande étroite) pour les applications |
| Registre | familier, neutre, formel | le formel est rare en darija : il faut l'importer |
| Code-switching | FR/EN/arabe | ~20 % des locuteurs l'auront naturellement |

### 2.2 Déroulé d'une session (45 min)

1. Accueil, lecture du formulaire de consentement, signature (`consent_ref`).
2. Remplissage de la fiche locuteur (`add-speaker`) : genre, âge, région, type
   de voix, environnement, micro, style de parole.
3. Enregistrement de 10 s de calibration (fond sonore de référence).
4. Lecture de 150 à 300 prompts (script **non préparé**, 2 s de pause entre
   les prompts, silence net pour permettre la segmentation).
5. 5 minutes de **conversation libre** (facultatif mais très précieux : c'est
   la source de parole la plus naturelle, avec hésitations et mots de liaison).
6. 10 s de calibration finale.
7. `validate-session --speaker spk001` : vérifie que tous les prompts ont un
   fichier et que les durées sont dans la plage.

### 2.3 Ce que le pipeline garantit

* le **texte exact** prononcé est conservé (`text_original` = prompt, non
  modifié) ;
* si un locuteur reformule, on conserve **sa** formulation (c'est elle qui
  est apprise par le TTS) et on note l'écart dans `notes` ;
* chaque fichier audio conserve un MD5 → les doublons de session sont
  détectés ;
* `speaker_id` stable et non nominatif ; les fiches de consentement sont
  conservées hors du dataset.

---

## 3. Datasets publics — évaluation

| Source | Naturacité du texte | Redistribuable | Commercial | Verdict |
|---|---|---|---|---|
| AtlasIA DODa | élevée si voix réelles | oui (CC-BY-SA) | oui | **prioritaire** (à vérifier : voix lues ou TTS ?) |
| AtlasIA Wiki Audio | moyenne (encyclopédique) | oui | oui | complément |
| anaszil Segmented Wiki | moyenne | à vérifier | à vérifier | contrôle d'alignement |
| Common Voice (darija) | élevée (lectures) | oui (CC0) | oui | **prioritaire** (filtration lourde) |
| MDC Moroccan ASR | élevée | après CGU | à vérifier | volume, après acceptation |
| MASSIVE ar-MA | **faible** (traduit de l'anglais) | oui | oui | alignement seulement |
| Casablanca | élevée (TV) | non (NC-ND) | non | **exclu** d'un livrable |
| Dvoice | élevée | à vérifier | à vérifier | à négocier |
| MDVC | élevée | oui (CC-BY) | oui | bon |
| MDER-MA | élevée + émotions | oui | oui | excellent pour la diversité |
| MORPHEME | phonémique | à vérifier | à vérifier | contrôle phonémique |

**Règle d'exclusion automatique** : toute source dont
`redistribution_ok = false` ou `commercial_ok = false` est marquée
`is_exportable = false` dans le registre, et le pipeline d'export la signale
dans `licenses_manifest.csv`. L'utilisateur décide ensuite du périmètre de
diffusion (interne, recherche, commercial).

---

## 4. Collecte web (texte)

### 4.1 Ce que l'on cherche

Des phrases **courtes**, **naturelles**, de **registre** varié, écrites par
des locuteurs natifs. La darija écrite en ligne est un excellent signal :
c'est de la langue réellement employée.

### 4.2 Sources

* Wikipédia en darija (`ary.wikipedia.org`, CC-BY-SA-4.0) : phrases
  relatively neutres, bonne couverture thématique.
* Sites d'information en darija (`goud.ma`) : registre journalistique,
  vocabulaire courant — **licence à vérifier**.
* Twitter/X en darija (corpus MAC, 18 000 tweets annotés) : registre très
  informel, abréviations, code-switching — **licence à vérifier**.
* Agrégats web (`sawalni-ai/fw-darija`, Atlaset) : volume, mais provenance
  difficile à tracer au niveau de la phrase.

### 4.3 Garde-fous implémentés

| Garde-fou | Implémentation |
|---|---|
| robots.txt | `RobotsCache` (cache par domaine, `can_fetch`) |
| liste blanche | `web.allow_domains` / `web.deny_domains` |
| identification | User-Agent explicite + `delay_seconds` |
| propreté | suppression nav/footer/script/form/iframe |
| filtres | 25–220 caractères, 4–40 mots, caractères arabes, score darija |
| doublons | hash du texte plié |
| provenance | URL, domaine, titre, licence, date, hash |
| clean-room | le texte scrapé n'entre **pas** dans le dataset TTS |

### 4.4 Vers un corpus TTS à partir du web

Deux usages légitimes :

1. **Banque de prompts** : les phrases scrapées servent à construire des
   sessions d'enregistrement (une phrase = un prompt) → le locuteur lit donc
   de la darija *réellement employée*.
2. **texte seul** : `processed/text_corpus/darija_text.csv`, utile pour
   l'évaluation d'un modèle de normalisation de texte ou pour un LLM darija.

> **Attention juridique** : même en CC-BY-SA, la redistribution impose
> l'attribution ; et un site dont les CGU interdisent le scraping ne doit pas
> être collecté, même si le contenu est publiquement accessible.

---

## 5. Audio autorisé

Sources possibles : archives radiophoniques, podcasts sous licence explicite,
Common Voice, Mozilla Data Collective, dépôts d'instituts.

Règles :

* audio **sans** transcription → étape ASR **puis** vérification humaine
  obligatoire avant intégration au split d'entraînement ;
* la segmentation (découpage d'un fichier long en utterances) doit conserver
  les timecodes → `source_detail` référence le fichier et le début/fin ;
* le fichier long d'origine est conservé dans `raw/` (traçabilité) ;
* la licence doit couvrir explicitement la **redistribution de_segments**.

---

## 6. Données synthétiques

Utiles pour :
* l'augmentation (multiplication d'un style/registre manquant) ;
* le pré-entraînement d'un encodeur ;
* les tests de robustesse.

Règles :
* `data_type = synthetic_tts`, `is_synthetic = true`, `source_detail` =
  `synth/<modèle>/<version>` ;
* **jamais** comptabilisées comme de la parole humaine dans les statistiques :
  `n_synthetic` vs `n_human` est reporté explicitement ;
* ne pas les mettre dans le split `test` (le test mesure la qualité du corpus
  humain) ;
* ne pas les mélanger avec de la parole humaine **du même locuteur**.

---

## 7. Boucle de qualité de la collecte

```
Collecte → Contrôle automatisé → File de revue humaine → Correction
     ↑                                                      │
     └────────────────────── feedback Diversity ←─────────┘
```

Le rapport de diversité (`reports/diversity_report.json`) indique les cibles
non atteintes (`target_min_speakers_met`, `target_min_regions_met`) : c'est le
tableau de bord qui pilote la campagne de collecte suivante (il manque X
locuteurs de la région Y, il manque Z phrases contenant des nombres…).
