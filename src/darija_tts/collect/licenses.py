"""Vérification des licences des sources externes.

Deux niveaux, volontairement distincts :

1. **Contrôle automatique** (`auto_check`) : on va chercher la page de licence
   et la fiche de la source, on relève le statut HTTP, le titre, et les
   mentions de licence trouvées dans le texte. C'est une **pré-vérification**
   : elle signale les incohérences, elle n'autorise rien.

2. **Validation humaine** (`record_verification`) : une personne confirme la
   licence après lecture de la page, et sa décision est écrite dans
   `configs/licenses_verified.yaml`. C'est ce fichier qui fait foi.

L'export du dataset TTS bloque les échantillons dont la source n'est pas
validée (`export.require_verified_license`).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from ..utils import LOG, ensure_dir, read_json, write_json

try:  # pragma: no cover
    import requests

    HAS_WEB = True
except Exception:  # pragma: no cover
    requests = None
    HAS_WEB = False

USER_AGENT = "darija-tts-dataset/0.1 (license verification)"

# marqueurs recherchés dans les pages de licence
LICENSE_MARKERS: List[str] = [
    "CC BY-SA 4.0", "CC BY-SA 4.0", "CC BY-SA 4.0",
    "CC BY 4.0", "CC BY 4.0", "CC BY 4.0",
    "CC BY-NC-ND 4.0", "CC BY-NC-ND 4.0", "CC BY-NC-ND 4.0",
    "CC BY-NC 4.0", "CC BY-NC 4.0", "CC BY-NC 4.0",
    "CC BY-NC-SA 4.0", "CC BY-NC-SA 4.0",
    "CC0 1.0", "CC0-1.0", "CC0",
    "Creative Commons Attribution-ShareAlike 4.0",
    "Creative Commons Attribution 4.0",
    "Creative Commons Attribution-NonCommercial-NoDerivatives 4.0",
    "Creative Commons Zero",
    "MIT License", "Apache License", "Open Data Commons",
    "non-commercial", "NonCommercial", "research purposes only",
    "Research Use Only", "ODC-By",
]


CANONICAL_IDS = [
    ("cc by nc nd 4.0", "cc-by-nc-nd-4.0"),
    ("cc by nc sa 4.0", "cc-by-nc-sa-4.0"),
    ("cc by nc 4.0", "cc-by-nc-4.0"),
    ("cc by sa 4.0", "cc-by-sa-4.0"),
    ("cc by 4.0", "cc-by-4.0"),
    ("cc0 1.0", "cc0-1.0"),
    ("creative commons zero", "cc0-1.0"),
    ("creative commons attribution sharealike 4.0", "cc-by-sa-4.0"),
    ("creative commons attribution noncommercial noderivatives 4.0", "cc-by-nc-nd-4.0"),
    ("creative commons attribution noncommercial 4.0", "cc-by-nc-4.0"),
    ("creative commons attribution 4.0", "cc-by-4.0"),
    ("mit license", "mit"),
    ("apache license", "apache-2.0"),
    ("open data commons", "odc-by"),
]


def canonical_license_id(text: str) -> Optional[str]:
    """Ramène une mention de licence à un identifiant canonique."""
    norm = _normalize_text(text)
    for needle, cid in CANONICAL_IDS:
        if needle in norm:
            return cid
    if "cc0" in norm:
        return "cc0-1.0"
    if norm.strip() in ("mit",):
        return "mit"
    return None


def _normalize_text(text: str) -> str:
    """Minuscules, séparateurs unifiés : « cc-by-sa-4.0 » -> « cc by sa 4.0 »."""
    t = (text or "").lower()
    t = re.sub(r"[-_/\\]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _fetch_json(url: str, timeout: int = 20) -> Optional[Dict[str, Any]]:
    if not HAS_WEB or not url:
        return None
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
        if resp.status_code >= 400:
            return None
        return resp.json()
    except Exception:
        return None


def hf_api_info(hf_id: str) -> Dict[str, Any]:
    """Métadonnées officielles d'un dataset Hugging Face (licence, gated, taille)."""
    data = _fetch_json(f"https://huggingface.co/api/datasets/{hf_id}")
    if not data:
        return {}
    card = data.get("cardData") or {}
    licenses = card.get("license") or []
    if isinstance(licenses, str):
        licenses = [licenses]
    gated = data.get("gated")
    info = {
        "api_license": ";".join(licenses),
        "gated": ("yes" if gated else "no") if gated is not None else "unknown",
        "access_note": (data.get("cardData") or {}).get("license_name") or "",
        "last_modified": data.get("lastModified", ""),
        "downloads": data.get("downloads", 0),
        "private": str(data.get("private", False)),
    }
    if gated:
        info["access_note"] = ("ACCÈS CONDITIONNEL : création d'un compte Hugging Face "
                               "et acceptation des conditions requises avant tout "
                               "téléchargement")
    return info


def zenodo_api_info(record_id: str) -> Dict[str, Any]:
    """Métadonnées officielles d'un dépôt Zenodo."""
    data = _fetch_json(f"https://zenodo.org/api/records/{record_id}")
    if not data:
        return {}
    meta = data.get("metadata", {})
    lic = meta.get("license") or {}
    return {
        "api_license": lic.get("id", "") or lic.get("title", ""),
        "gated": "no",
        "access_note": meta.get("access_right", "") or lic.get("title", ""),
    }


def github_api_info(url: str) -> Dict[str, Any]:
    """Métadonnées officielles d'un dépôt GitHub (licence SPDX)."""
    m = re.search(r"github\.com/([^/]+)/([^/#?]+)", url or "")
    if not m:
        return {}
    owner, repo = m.group(1), m.group(2).rstrip(".git")
    data = _fetch_json(f"https://api.github.com/repos/{owner}/{repo}")
    if not data:
        return {}
    lic = data.get("license") or {}
    return {
        "api_license": lic.get("spdx_id", "") or lic.get("name", ""),
        "gated": "no",
        "access_note": (f"dépôt GitHub {owner}/{repo}"
                        + (f" (archived)" if data.get("archived") else "")),
    }


def _normalize_license(text: str) -> str:
    """« CC-BY-SA-4.0 » → « cc by sa 4.0 » (comparaison robuste)."""
    return _normalize_text(text)


def _license_aliases(license_id: str) -> List[str]:
    """Toutes les écritures possibles d'un identifiant de licence."""
    norm = _normalize_license(license_id)
    out = {norm}
    simple = norm.replace(" ", "")
    out.add(simple)
    if "cc" in norm:
        if "sa" in norm:
            out.update({"cc by sa 4.0", "ccbysa4.0", "cc by-sa 4.0",
                        "creative commons attribution sharealike 4.0"})
        elif "nc" in norm and "nd" in norm:
            out.update({"cc by nc nd 4.0", "ccby ncn d4.0".replace(" ", ""),
                        "creative commons attribution noncommercial noderivatives 4.0"})
        elif "nc" in norm and "sa" in norm:
            out.update({"cc by nc sa 4.0", "ccby ncs a4.0".replace(" ", "")})
        elif "nc" in norm:
            out.update({"cc by nc 4.0", "ccbync4.0"})
        elif "cc0" in norm or "zero" in norm:
            out.update({"cc0 1.0", "cc0", "creative commons zero"})
        else:
            out.update({"cc by 4.0", "ccby4.0",
                        "creative commons attribution 4.0"})
    if "mit" in norm:
        out.add("mit license")
    if "apache" in norm:
        out.add("apache license")
    if "odc" in norm:
        out.add("odc by")
    return sorted(out)


@dataclass
class LicenseCheck:
    source_id: str
    url: str
    license_url: str
    declared_license: str
    http_status: Optional[int] = None
    page_title: str = ""
    detected: List[str] = field(default_factory=list)
    status: str = "unchecked"      # match | mismatch | not_found | unreachable | unchecked
    checked_at: str = ""
    evidence_sha: str = ""
    message: str = ""
    api_license: str = ""          # licence lue par API (source de vérité)
    gated: str = ""                # accès conditionnel (HF) / True / False
    access_note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "declared_license": self.declared_license,
            "api_license": self.api_license,
            "gated": self.gated,
            "access_note": self.access_note,
            "license_url": self.license_url,
            "url": self.url,
            "http_status": self.http_status or "",
            "page_title": self.page_title,
            "detected_licenses": "; ".join(self.detected),
            "status": self.status,
            "checked_at": self.checked_at,
            "evidence_sha256": self.evidence_sha,
            "message": self.message,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fetch(url: str, timeout: int = 20) -> Optional[Any]:
    if not HAS_WEB or not url:
        return None
    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT,
                                                         "Accept-Language": "en"})
        return resp
    except Exception as exc:
        LOG.debug("échec de récupération %s : %s", url, exc)
        return None


def _extract_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()[:300]
    m = re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"', html, re.IGNORECASE)
    return m.group(1).strip()[:300] if m else ""


def _strip_html(html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text)


def auto_check(source: Dict[str, Any]) -> LicenseCheck:
    """Pré-vérification automatique d'une source (API officielle + page)."""
    check = LicenseCheck(
        source_id=source.get("id", "unknown"),
        url=source.get("url", ""),
        license_url=source.get("license_url", "") or source.get("url", ""),
        declared_license=source.get("license", "unknown"),
        checked_at=_now(),
    )
    if not HAS_WEB:
        check.status = "unreachable"
        check.message = "requests indisponible"
        return check

    # -- 1. métadonnées par API (source de vérité quand elle existe) -------- #
    hf_id = source.get("hf_id") or (source.get("id", "") if source.get("access") == "huggingface" else "")
    api_info: Dict[str, Any] = {}
    if hf_id:
        api_info = hf_api_info(hf_id)
    else:
        m = re.search(r"zenodo\.org/records/(\d+)", source.get("url", ""))
        if m:
            api_info = zenodo_api_info(m.group(1))
        else:
            api_info = github_api_info(source.get("url", ""))
    if api_info:
        check.api_license = api_info.get("api_license", "")
        check.gated = api_info.get("gated", "")
        check.access_note = api_info.get("access_note", "")

    # -- 2. pages web ------------------------------------------------------- #
    targets = [u for u in (check.license_url, check.url) if u]
    haystack = ""
    statuses = []
    for url in targets:
        resp = _fetch(url)
        if resp is None:
            statuses.append("ERR")
            continue
        statuses.append(str(resp.status_code))
        check.http_status = resp.status_code
        if resp.status_code >= 400:
            continue
        html = resp.text
        haystack += " " + _strip_html(html)
        if not check.page_title:
            check.page_title = _extract_title(html)
        check.evidence_sha = hashlib.sha256(html.encode("utf-8", "ignore")).hexdigest()[:16]

    low = _normalize_text(haystack)
    check.detected = sorted({m for m in LICENSE_MARKERS if _normalize_text(m) in low})

    # -- 3. comparaison ----------------------------------------------------- #
    declared_id = canonical_license_id(check.declared_license) or _normalize_license(
        check.declared_license)
    candidates = list(check.detected)
    if check.api_license:
        candidates.extend(check.api_license.split(";"))
    found_ids = {canonical_license_id(c) for c in candidates if canonical_license_id(c)}
    matched = [c for c in candidates
               if canonical_license_id(c) == declared_id
               or _normalize_license(c) in _license_aliases(check.declared_license)]

    if len(found_ids) > 1:
        # plusieurs licences contradictoires : on ne tranche pas automatiquement
        check.status = "ambiguous"
        check.message = ("plusieurs licences mentionnées (" + ", ".join(sorted(found_ids))
                         + f") alors que le registre annonce '{check.declared_license}'"
                         + (" : arbitrage humain nécessaire" if declared_id not in found_ids else ""))
    elif matched:
        check.status = "match"
        origin = "API" if check.api_license and canonical_license_id(check.api_license) == declared_id else "page"
        check.message = f"licence déclarée confirmée ({matched[0]}, source : {origin})"
    elif check.api_license:
        check.status = "mismatch"
        check.message = (f"la licence officielle est '{check.api_license}' mais le registre "
                         f"annonce '{check.declared_license}'")
    elif check.detected:
        check.status = "mismatch"
        check.message = ("la page mentionne " + ", ".join(check.detected[:4])
                         + f" mais la licence déclarée est {check.declared_license}")
    else:
        check.status = "not_found"
        check.message = ("aucune mention de licence exploitable "
                         f"({', '.join(statuses)}) : vérification manuelle obligatoire")
    if check.declared_license.lower() in ("unknown", "to_verify"):
        check.status = "mismatch" if (check.detected or check.api_license) else "not_found"
        check.message = ("licence non déclarée dans le registre : à déterminer manuellement"
                         + (f" (API : {check.api_license})" if check.api_license else ""))
    if check.gated == "yes":
        check.message += " | ACCÈS CONDITIONNEL (gated)"
    return check


# --------------------------------------------------------------------------- #
# Registre de validation humaine
# --------------------------------------------------------------------------- #
VERIFICATIONS_FILE = "licenses_verified.yaml"


def verifications_path(config_dir: Path) -> Path:
    return Path(config_dir) / VERIFICATIONS_FILE


def load_verifications(config_dir: Path) -> Dict[str, Any]:
    path = verifications_path(config_dir)
    if not path.exists():
        return {"verifications": {}}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("verifications", {})
    return data


def save_verifications(config_dir: Path, data: Dict[str, Any]) -> Path:
    path = verifications_path(config_dir)
    ensure_dir(path.parent)
    header = (
        "# VALIDATION HUMAINE DES LICENCES\n"
        "# Ce fichier fait foi : l'export du dataset TTS bloque toute source\n"
        "# dont le statut n'est pas « confirmed ».\n"
        "#\n"
        "# status : confirmed | rejected | pending\n"
        "# verified_by : nom du vérificateur\n"
        "# verified_at : date de vérification (ISO)\n"
        "# evidence : capture / PDF / lien vers la preuve\n"
    )
    body = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=100)
    path.write_text(header + body, encoding="utf-8")
    return path


def record_verification(
    config_dir: Path,
    source_id: str,
    status: str = "confirmed",
    license_id: str = "",
    license_url: str = "",
    verified_by: str = "",
    note: str = "",
    evidence: str = "",
    evidence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Enregistre une validation humaine (ou un rejet)."""
    data = load_verifications(config_dir)
    entry = {
        "status": status,
        "license": license_id,
        "license_url": license_url,
        "verified_by": verified_by,
        "verified_at": _now(),
        "note": note,
        "evidence": evidence,
    }
    data["verifications"][source_id] = entry
    save_verifications(config_dir, data)

    if evidence_dir:
        ensure_dir(evidence_dir)
        write_json(evidence_dir / f"{source_id}.json", entry)
    return entry


def verification_status(config_dir: Path, source_id: str) -> str:
    data = load_verifications(config_dir)
    entry = data.get("verifications", {}).get(source_id)
    return (entry or {}).get("status", "pending")


def run_auto_checks(sources: Sequence[Dict[str, Any]], config_dir: Path,
                    evidence_dir: Optional[Path] = None) -> List[LicenseCheck]:
    """Contrôle automatique de toutes les sources du registre."""
    checks: List[LicenseCheck] = []
    for source in sources:
        if source.get("kind") in ("human_recording", "synthetic"):
            continue
        LOG.info("vérification automatique : %s", source.get("id"))
        check = auto_check(source)
        checks.append(check)
        if evidence_dir:
            ensure_dir(evidence_dir)
            write_json(evidence_dir / f"{check.source_id}_auto.json", check.as_dict())
    return checks


def check_summary(checks: Sequence[LicenseCheck]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in checks:
        out[c.status] = out.get(c.status, 0) + 1
    return out
