# Politique de normalisation de la darija

Référence normative du projet. Toute modification doit être versionnée ici
et reflétée dans `configs/default.yaml` (section `normalization`).

---

## 1. Décision

**Écriture canonique : alphabet arabe.** L'Arabizi est conservé à côté, dans
un champ distinct, comme forme de recherche et forme d'entrée d'inférence.

Motifs :

1. **Non-ambiguïté** — l'Arabizi encode mal les phonèmes darija :
   `ch/sh`, `3/3a`, `9/9a`, `7`, `2`, `gg`, `kifach/kifash`, `mn/men`…
   Un corpus « Chno katdir? » ne permet pas de décider de la prononciation.
2. **Expressivité** — l'alphabet arabe permet d'écrire les sons absents de
   l'arabe standard : `ڭ` (g), `ڨ` (bb), `ڤ` (v), `ڥ` (h), `ݣ` (3/ʕ), `گ`,
   `ڧ`, `ک`. C'est indispensable pour un TTS darija.
3. **Interopérabilité** — un frontend text→phonème darija s'écrit en
   alphabet arabe ; l'Arabizi est une couche d'entrée, pas une cible.
4. **Traçabilité** — l'Arabizi reste dans `text_arabizi`, donc on peut
   remonter à la source (chat, réseau social) et rejouer la conversion.

---

## 2. Les cinq champs texte

| Champ | Défini par | Modifiable | Usage |
|---|---|---|---|
| `text_original` | la source | non | traçabilité, diff, revue humaine |
| `text_normalized` | le pipeline | oui | forme canonique du corpus |
| `text_tts` | le pipeline | oui | entrée finale du TTS |
| `text_arabizi` | la source ou généré | oui | recherche, évaluation, frontend d'inférence |
| `text_key` / `text_key_roman` | le pipeline | non | déduplication, fuite inter-split |

---

## 3. Règles de normalisation (`text_normalized`)

| Règle | Transformation | Exemple |
|---|---|---|
| Unicode | NFC | — |
| Espaces | insécables → espaces, espaces multiples → 1 | `a  b` → `a b` |
| Diacritiques arabes (tashkeel) | conservés dans `text_normalized` ? **Non** : retirés | `كَدير` → `كدير` |
| Tatweel `ـ` | supprimé | `شــنو` → `شنو` |
| Alef | `أ إ آ ٱ` → `ا` | `أحمد` → `احمد` |
| Alif maqsura | `ى` → `ي` | `مصطفى` → `مصطفي` |
| Ta marbuta | `ة` → `ه` | `نعمة` → `نعمه` |
| Hamza sur ligne | `ؤ` → `و`, `ئ` → `ي` | `مؤمن` → `مومن` |
| Chiffres | arabo-indins `٠-٩` et persans `۰-۹` → ASCII | `٢٠٢٤` → `2024` |
| Ponctuation | inchangée (canonicale) | `؟` conservé |

> Note : le tashkeel est retiré **parce que** le TTS ne l'exploite pas et
> qu'il multiplie les variantes d'une même phrase. La forme vocalisée exacte
> reste dans `text_original`.

---

## 4. Règles de la forme TTS (`text_tts`)

À partir de `text_normalized` :

1. **symboles dépliés** : `€` → `يورو`, `$` → `دولار`, `%` → `بالمائة`,
   `&` → `و`, `+` → `زائد`, `=` → `يساوي`, `°` → `درجة` ;
2. **nombres dépliés en mots** : `1500` → `ألف وخمسمائة`, `4` → `أربعة`,
   `3.5` → `ثلاثة فاصلة خمسة`, `12%` → `اثنا عشر بالمائة` ;
3. diacritiques retirés (si encore présents) ;
4. ponctuation terminale garantie (`؟`, `.`) ;
5. aucune autre modification.

La conversion des nombres utilise les mots cardinals arabes standards
(`UNITS`, `TEENS`, `TENS`, `HUNDREDS` dans `text/normalize.py`). Pour les
**années**, une règle spécifique peut être ajoutée (lecture « ألفين
وأربعة وعشرين » vs « ألف تسعمائة وأربعة وعشرين ») : c'est un paramètre à
activer selon le modèle cible.

---

## 5. Conversion Arabizi → Arabe

`src/darija_tts/text/arabizi.py`.

1. **Lexique** (~250 entrées) : mots darija fréquents et leurs variantes
   (`chno / chnou / shno` → `شنو` ; `wach / wash` → `واش`…).
2. **Règles de repli** pour les mots hors lexique : digraphes (`ch→ش`,
   `sh→ش`, `gh→غ`, `kh→خ`, `3→ع`, `9→ق`, `7→ح`, `2→ت`…), voyelles
   (`a→ا`, `i→ي`, `u→و`, `e→ي`).
3. **Mots latins** (français/anglais) conservés tels quels → c'est le
   code-switching, il doit rester visible.
4. **Score de confiance** = proportion de mots trouvés au lexique, pondérée
   par les mots hors lexique.
   * `≥ 0.6` → conversion acceptée ;
   * `< 0.6` → `review_flags += arabizi_low_confidence`, l'échantillon part
     en revue humaine.

La conversion inverse (arabe → latin) se fait **par lexique** pour produire
une forme latine stable (`arabic_to_arabizi_words`), ce qui est indispensable
pour comparer un texte arabe et un texte Arabizi.

---

## 6. Clés de déduplication

### 6.1 `text_key` (arabe)

Pliage de niveau `medium` (configurable) :

1. NFC, retrait tashkeel/tatweel, chiffres → ASCII ;
2. ponctuation → espace ;
3. minuscules ;
4. unification des lettres (`أإآٱ→ا`, `ى→ي`, `ة→ه`, `ؤ→و`, `ئ→ي`,
   hamza isolée supprimée) ;
5. table de variantes explicites (`resources/darija_variants.csv`) ;
6. **retrait du préfixe verbal de personne** : `ك`/`كت`/`كن` → `دير`
   (liste d'arrêt pour éviter les faux positifs : `كتير`, `كتاب`, `كتابة`,
   `كنيسة`, `كاين`…) ;
7. SHA-1.

Niveau `heavy` (optionnel) : en plus, rapprochement des lettres darija
spécifiques (`ڭ→ك`, `ݣ→ع`, `ڤ→ف`, `ڥ→ه`, `ڨ→ب`).

### 6.2 `text_key_roman` (latin)

Minuscules, sans accents, sans ponctuation, table de variantes, retrait du
préfixe latin (`k`, `kt`, `kat`, `kan`, `kn`, `kant`) avec liste d'arrêt.

### 6.3 Effet attendu

| Variantes | `text_key` | `text_key_roman` |
|---|---|---|
| `شنو كدير؟` | identique | identique |
| `شنو كتدير؟` | identique | identique |
| `شنو كندير؟` | identique | identique |
| `Chno katdir?` | identique | identique |
| `Chno katdir daba?` | différent (mot en plus) | différent |

Les variantes **avec contenu supplémentaire** (`daba`) restent distinctes :
c'est correct, ce ne sont pas les mêmes phrases.

### 6.4 Table de variantes manuelle

`resources/darija_variants.csv` — format `canonical,variant1,variant2,…` :

```csv
كتدير,كدير,كتديري,كندير
```

Elle permet de fusionner explicitement des graphies équivalentes que
l'automatique raterait, sans risque de faux positif.

---

## 7. Ce qui n'est **pas** fait (et pourquoi)

* **Pas de traduction.** Le pipeline ne traduit jamais une phrase vers la
  darija. Les phrases doivent être écrites par des natifs (ou lues par eux).
* **Pas de correction grammaticale.** On ne «standardise » pas la darija en
  MSA : `ماشي` reste `ماشي`.
* **Pas de suppression du code-switching.** Le français incrusté est conservé
  et signalé (`code_switching`) : il fait partie de la parole marocaine.
* **Pas de normalisation sémantique** des verbes (lemmatisation complète) :
  trop risqué en darija, le retrait du seul préfixe verbal suffit.

---

## 8. Points d'attention pour la suite

* La table de variantes doit être **améliorée par les locuteurs natifs** :
  c'est le meilleur endroit pour encoder les graphies régionales
  (`كتدير` vs `كتدير` vs `كندير`).
* Le lexique Arabizi → Arabe doit être étendu avec les mots du corpus web
  collecté (boucle de retroaction : `text_corpus` → lexique).
* Un **front-end graphème→phonème** darija reste à écrire : c'est la pièce
  manquante pour l'entraînement (voir README §12).
