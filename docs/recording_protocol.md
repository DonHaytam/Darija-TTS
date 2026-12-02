# Protocole d'enregistrement et consentement

Code associé : `src/darija_tts/collect/recording.py`.

---

## 1. Matériel

| Élément | Recommandation | Minimum acceptable |
|---|---|---|
| Micro | condensateur cardioïde ou lavalier | micro USB cardioïde |
| Distance bouche/micro | 15–20 cm | 20–30 cm |
| Angle | 45° (évite les plosives) | de face |
| Interface | carte son externe | carte son interne |
| Traitement | **aucun** (ni AGC, ni réduction de bruit, ni compression) | aucun |
| Format | WAV 24 bits | WAV 16 bits |
| Fréquence | 48 kHz (sera rééchantillonné à 22 050 Hz) | 44,1 kHz |
| Pièce | rideaux/tapis, porte fermée, pas de ventilateur ni de frigo | pièce calme |
| Stabilité | alimentation sur secteur, câble fixé | — |

> L'AGC et la réduction de bruit déforment le signal de façon non linéaire :
> le modèle TTS apprendra ces artefacts. Enregistrement brut uniquement.

---

## 2. Déroulé d'une session (≈ 45 min)

| Étape | Durée | Contenu |
|---|---|---|
| 1. Accueil + consentement | 10 min | lecture du formulaire, signature, `consent_ref` |
| 2. Fiche locuteur | 5 min | genre, âge, région, voix, environnement, micro, style |
| 3. Calibration | 1 min | 10 s de silence + 10 s de parole continue |
| 4. Lecture des prompts | 25 min | 150–300 phrases, **script non préparé** |
| 5. Conversation libre | 5 min | 5 min de discussion — parole spontanée |
| 6. Calibration finale | 1 min | identique à l'étape 3 |

### Règles de lecture

* le locuteur lit **une fois**, à vitesse naturelle, **sans se préparer** ;
* une **pause de 2 s** entre les phrases (le silence permet la segmentation
  automatique et la suppression des silences par `process-audio`) ;
* ne pas s'arrêter pour s'inspirer : les hésitations font partie de la
  parole naturelle, mais on ne les veut pas non plus dans un corpus de
  lecture propre → convention : on reprend la phrase si le locuteur se
  trompe, et on **supprime** l'enregistrement raté ;
* éviter de lire les chiffres : le prompt contient déjà la forme écrite, le
  locuteur prononce naturellement.

---

## 3. Organisation du fichier

```
data/raw/recordings/
├── manifest.csv                  # index de tous les enregistrements
├── spk001/
│   ├── prompts_spk001.csv        # fiche de lecture
│   ├── consent_spk001_fr.md      # consentement signé (à conserver hors dataset)
│   ├── consent_spk001_ar.md
│   ├── spk001_p0000.wav
│   └── ...
└── spk002/
```

`manifest.csv` — une ligne par fichier :

```
id,text_original,speaker_id,audio_path_local,source,source_detail,data_type,
license,license_url,license_verified,language,dialect,dialect_region,style,
gender,consent_status,transcription_source
```

`audio_path_local` peut être absolu ou relatif au dossier du manifest.

---

## 4. Consentement

Modèle bilingue fourni par le code (`render_consent`) :

```
python -m darija_tts.cli consent --speaker spk001 --consent-ref CONSENT-0001 \
       --scope "recherche et développement non commercial" \
       --can-publish "non (corpus interne)" --can-commercialize "non"
```

Le formulaire couvre :

1. l'objet (enregistrement de voix pour un corpus TTS) ;
2. les données collectées (audio, transcription, métadonnées de locuteur) ;
3. les données **non** collectées (nom, coordonnées, adresse) ;
4. le périmètre d'usage, la diffusion, l'usage commercial ;
5. la durée de conservation et le droit de retrait ;
6. la signature.

### Règles de gestion

* `consent_status = signed` est **obligatoire** avant intégration ;
* `pending` ou `withdrawn` ⇒ l'échantillon est exclu de l'export ;
* `consent_reference` pointe vers le formulaire signé (conservé hors du
  dataset distribué) ;
* aucune donnée identifiante dans `metadata.csv` ni `speakers.csv` ;
* le retrait d'un locuteur ⇒ suppression de ses fichiers de `processed/audio/`
  **et** des lignes correspondantes dans les exports.

---

## 5. Vérification d'une session

```bash
python -m darija_tts.cli validate-session --speaker spk001
```

Renvoie : nombre de prompts, nombre de fichiers enregistrés, prompts
manquants, fichiers hors plage de durée, taux de complétion.

Objectif : ≥ 95 % de complétion.

---

## 6. Après la session

```bash
python -m darija_tts.cli normalize       # intègre le manifest
python -m darija_tts.cli process-audio   # normalise + qualité
python -m darija_tts.cli align           # cohérence texte/audio
```

Puis vérifier dans `reports/quality_report.csv` et `reports/review_queue.csv`
que rien n'est signalé pour ce locuteur avant de le figer dans un split.

---

## 7. Checklist de diversity par locuteur

| Case | ✔ |
|---|---|
| Genre couvert | |
| Région documentée | |
| Voix distinguishable (pas deux locuteurs trop proches) | |
| 150+ phrases lues | |
| Registre varié (questions, commandes, quotidien, professionnel, formel) | |
| Phrases longues incluses (≥ 5 phrases > 120 caractères) | |
| Nombres et dates inclus | |
| Noms propres inclus | |
| Code-switching présent chez au moins un locuteur | |
