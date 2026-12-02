"""Outils de session d'enregistrement : fiches de lecture, cartes locuteur,
validation de session, modèle de consentement.

Le protocole d'enregistrement (recommandations) :
  * micro **à condensateur** ou lavalier, distance 15-20 cm, boca à 45° ;
  * environnement calme, rideaux/tapis, pas de ventilateur ni de frigo ;
  * **22 050 Hz / mono / 24 bit** minimum, WAV non compressé ;
  * chaque locuteur lit **150 à 300 phrases** issues du jeu de prompts ;
  * 3 répétitions de la fiche de calibration (10 s) au début et à la fin ;
  * une pause de 2 s entre les phrases (silence net, utile à la segmentation).
"""
from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..schema import SPEAKER_COLUMNS
from ..utils import LOG, ensure_dir, read_csv, write_csv

PROMPT_COLUMNS = [
    "prompt_id",
    "category",
    "text",
    "target_min_s",
    "target_max_s",
    "notes",
]


def load_prompt_pool(path: str | Path) -> List[Dict[str, str]]:
    return read_csv(path)


def build_prompt_sheet(
    speaker_id: str,
    prompts: Sequence[Dict[str, str]],
    out_dir: Path,
    n_prompts: int = 200,
    seed: int = 0,
) -> Path:
    """Sélectionne un jeu de prompts équilibré et écrit la fiche de lecture."""
    import random

    rng = random.Random(seed + hash(speaker_id) % 10_000)
    by_cat: Dict[str, List[Dict[str, str]]] = {}
    for p in prompts:
        by_cat.setdefault(p.get("category", "misc"), []).append(p)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    cats = sorted(by_cat)
    selected: List[Dict[str, str]] = []
    idx = {c: 0 for c in cats}
    while len(selected) < n_prompts and any(idx[c] < len(by_cat[c]) for c in cats):
        for c in cats:
            if len(selected) >= n_prompts:
                break
            if idx[c] < len(by_cat[c]):
                selected.append(by_cat[c][idx[c]])
                idx[c] += 1

    rows = []
    for i, p in enumerate(selected):
        rows.append(
            {
                "prompt_id": f"{speaker_id}_p{i:04d}",
                "category": p.get("category", "misc"),
                "text": p.get("text", ""),
                "target_min_s": p.get("target_min_s", "1.5"),
                "target_max_s": p.get("target_max_s", "8.0"),
                "notes": p.get("notes", ""),
            }
        )
    out_dir = ensure_dir(out_dir)
    path = out_dir / f"prompts_{speaker_id}.csv"
    write_csv(path, rows, PROMPT_COLUMNS)
    if len(rows) < n_prompts:
        LOG.warning(
            "banque de prompts épuisée : %d prompts sur %d demandés pour %s "
            "(enrichir resources/seed_prompts.csv pour couvrir %d phrases)",
            len(rows), n_prompts, speaker_id, n_prompts,
        )
    LOG.info("fiche de lecture pour %s : %d prompts -> %s", speaker_id, len(rows), path)
    return path


def build_speaker_card(
    speaker_id: str,
    info: Dict[str, Any],
    out_dir: Path,
) -> Dict[str, Any]:
    """Crée/actualise la ligne d'un locuteur dans speakers.csv."""
    out_dir = ensure_dir(out_dir)
    path = out_dir / "speakers.csv"
    rows = read_csv(path)
    by_id = {r.get("speaker_id"): r for r in rows}

    record: Dict[str, Any] = {c: "" for c in SPEAKER_COLUMNS}
    record.update({k: v for k, v in info.items() if k in SPEAKER_COLUMNS})
    record["speaker_id"] = speaker_id
    record.setdefault("language", "ary")
    if not record.get("consent_status"):
        record["consent_status"] = "pending"
    if not record.get("consent_date"):
        record["consent_date"] = datetime.now(timezone.utc).date().isoformat()

    if speaker_id in by_id:
        merged = dict(by_id[speaker_id])
        merged.update({k: v for k, v in record.items() if v not in ("", None)})
        by_id[speaker_id] = merged
    else:
        by_id[speaker_id] = record
    write_csv(path, list(by_id.values()), SPEAKER_COLUMNS)
    return by_id[speaker_id]


def validate_recording_session(
    speaker_id: str,
    prompts_path: str | Path,
    raw_dir: str | Path,
    min_duration: float = 0.6,
    max_duration: float = 20.0,
) -> Dict[str, Any]:
    """Vérifie qu'un locuteur a bien enregistré toutes les phrases demandées.

    Attend des fichiers nommés `<speaker_id>_pXXXX.wav` dans `raw_dir`.
    """
    prompts = read_csv(prompts_path)
    raw_dir = Path(raw_dir)
    missing: List[str] = []
    out_of_range: List[Dict[str, Any]] = []
    found = 0

    for p in prompts:
        pid = p["prompt_id"]
        candidates = sorted(raw_dir.glob(f"{pid}.*"))
        if not candidates:
            missing.append(pid)
            continue
        found += 1
        try:
            from ..audio.io import probe

            info = probe(candidates[0])
            if info.duration < min_duration or info.duration > max_duration:
                out_of_range.append(
                    {"prompt_id": pid, "duration": info.duration, "file": str(candidates[0])}
                )
        except Exception as exc:
            out_of_range.append({"prompt_id": pid, "duration": None, "file": str(candidates[0]),
                                  "error": str(exc)})

    return {
        "speaker_id": speaker_id,
        "n_prompts": len(prompts),
        "n_recorded": found,
        "n_missing": len(missing),
        "missing": missing,
        "n_out_of_range": len(out_of_range),
        "out_of_range": out_of_range,
        "completion_rate": round(found / max(len(prompts), 1), 3),
    }


CONSENT_TEMPLATE_FR = """# Formulaire de consentement — Enregistrement de la voix (Darija marocaine)

**Reference :** {consent_ref}
**Locuteur (speaker_id) :** {speaker_id}
**Date :** {date}

## 1. Objet
Vous allez enregistrer des phrases en darija marocaine afin de constituer un
corpus de données vocales. Ces enregistrements sont destinés à l'entraînement
et/ou à l'adaptation (*fine-tuning*) de modèles de synthèse vocale (TTS).

## 2. Ce qui est collecté
- des fichiers audio de votre voix lisant des phrases ;
- la transcription exacte des phrases lues ;
- des métadonnées : genre, tranche d'âge, région d'origine (variété de darija),
  type de voix, style de parole, conditions d'enregistrement.

## 3. Ce qui n'est PAS collecté
Aucune donnée sensible : pas de nom complet, pas de coordonnées, pas de
numéro de téléphone, pas d'adresse. La fiche est anonymisée par un
`speaker_id` (`{speaker_id}`).

## 4. Utilisation et licence
- Usage : recherche scientifique et développement de modèles TTS.
- Licence accordé : {scope}
- Diffusion publique du corpus : {can_publish}
- Usage commercial : {can_commercialize}
- Conservation : durée du projet ; révocation possible à tout moment par
  simple demande écrite (les fichiers concernés sont alors supprimés et
  l registrations retirées des versions publiées).

## 5. Conditions d'enregistrement
Enregistrement non rémunéré / rémunéré selon la convention signée
séparément. Aucun transfert à un tiers sans votre accord écrit.

## 6. Retrait
Vous pouvez retirer votre consentement à tout moment, sans justification.

## 7. Signature
Nom (ou initiale) : ______________________  Date : ____________
Signature : ______________________
"""

CONSENT_TEMPLATE_AR = """# موافقة على التسجيل الصوتي (الدارجة المغربية)

**المرجع:** {consent_ref}
**المتحدث (speaker_id):** {speaker_id}
**التاريخ:** {date}

## 1. الهدف
غادي تقرأ جمل بالدارجة باش نبنيو مجموعة ديال البيانات الصوتية. هاد البيانات
غادي تخدم لتدريب ولا لتعديل (fine-tuning) نماذج تحويل النص لكلام (TTS).

## 2. شنو غادي نجمعو
- ملفات صوتية ديال صوتك وأنت كتقرا الجمل.
- النص ديال الجمل بحال ما تقراها بالضبط.
- معلومات بسيطة: الجنس، العمر، الجهة ديالك (نوع الدارجة)، نوع الصوت، أسلوب
  الكلام، وظروف التسجيل.

## 3. شنو ما غاديش نجمعو
ماشي أي معلومة حساسة: لا سميتك الكاملة، لا الهاتف، لا العنوان.

## 4. الاستعمال
الاستعمال: البحث العلمي و التطوير ديال نماذج TTS.
الرخصة: {scope}
النشر العمومي: {can_publish}
الاستعمال التجاري: {can_commercialize}

## 5. حق التراجع
تقدر تتراجع في أي وقت بلا سبب، وغادي نحيدو الملفات ديالك.

**الإمضاء:** ______________________  **التاريخ:** ____________
"""


def render_consent(
    speaker_id: str,
    consent_ref: str,
    scope: str = "usage recherche et développement non commercial",
    can_publish: str = "non (corpus interne)",
    can_commercialize: str = "non",
    date: Optional[str] = None,
    out_dir: Optional[Path] = None,
) -> str:
    date = date or datetime.now(timezone.utc).date().isoformat()
    fields = {
        "consent_ref": consent_ref,
        "speaker_id": speaker_id,
        "date": date,
        "scope": scope,
        "can_publish": can_publish,
        "can_commercialize": can_commercialize,
    }
    text_fr = CONSENT_TEMPLATE_FR.format(**fields)
    text_ar = CONSENT_TEMPLATE_AR.format(**fields)
    if out_dir:
        out_dir = ensure_dir(out_dir)
        (out_dir / f"consent_{speaker_id}_fr.md").write_text(text_fr, encoding="utf-8")
        (out_dir / f"consent_{speaker_id}_ar.md").write_text(text_ar, encoding="utf-8")
    return text_fr + "\n\n" + ("-" * 70) + "\n\n" + text_ar
