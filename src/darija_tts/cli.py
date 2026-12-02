"""Interface en ligne de commande du pipeline Darija TTS.

Exemples :
    python -m darija_tts.cli init
    python -m darija_tts.cli collect-web --source wiki_ary --urls urls.txt
    python -m darija_tts.cli import-public --source doda_audio
    python -m darija_tts.cli normalize
    python -m darija_tts.cli process-audio
    python -m darija_tts.cli transcribe --backend faster-whisper
    python -m darija_tts.cli align
    python -m darija_tts.cli dedup
    python -m darija_tts.cli filter
    python -m darija_tts.cli splits
    python -m darija_tts.cli reports
    python -m darija_tts.cli export
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import load_config, load_sources
from .utils import LOG, ensure_dir, read_csv, write_csv


def _print(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Commandes
# --------------------------------------------------------------------------- #
def cmd_init(args, cfg) -> int:
    from .pipeline import stage_init_dirs

    _print(stage_init_dirs(cfg))
    return 0


def cmd_collect_web(args, cfg) -> int:
    from .pipeline import stage_collect_web

    urls: List[str] = []
    if args.urls:
        urls = [u.strip() for u in Path(args.urls).read_text(encoding="utf-8").splitlines() if u.strip()]
    if args.url:
        urls.extend(args.url)
    if not urls and not args.sitemap:
        LOG.error("aucune URL fournie (--url, --urls ou --sitemap)")
        return 2
    _print(stage_collect_web(cfg, urls, source_id=args.source, limit=args.limit,
                             sitemap=args.sitemap))
    return 0


def cmd_import_public(args, cfg) -> int:
    from .pipeline import stage_import_public

    kwargs: Dict[str, Any] = {}
    if args.max_samples:
        kwargs["max_samples"] = args.max_samples
    if args.text_field:
        kwargs["text_field"] = args.text_field
    if args.audio_field:
        kwargs["audio_field"] = args.audio_field
    try:
        _print(stage_import_public(cfg, args.source, **kwargs))
    except KeyError as exc:
        LOG.error(str(exc))
        return 2
    return 0


def cmd_normalize(args, cfg) -> int:
    from .pipeline import stage_normalize

    _print(stage_normalize(cfg))
    return 0


def cmd_process_audio(args, cfg) -> int:
    from .pipeline import stage_process_audio

    _print(stage_process_audio(cfg, overwrite=args.overwrite))
    return 0


def cmd_transcribe(args, cfg) -> int:
    from .pipeline import stage_transcribe

    _print(stage_transcribe(cfg, backend=args.backend, model=args.model,
                            only_missing=not args.all, limit=args.limit))
    return 0


def cmd_align(args, cfg) -> int:
    from .pipeline import stage_align

    _print(stage_align(cfg))
    return 0


def cmd_dedup(args, cfg) -> int:
    from .pipeline import stage_dedup

    _print(stage_dedup(cfg, apply=not args.dry_run))
    return 0


def cmd_filter(args, cfg) -> int:
    from .pipeline import stage_filter

    _print(stage_filter(cfg))
    return 0


def cmd_splits(args, cfg) -> int:
    from .pipeline import stage_splits

    if args.strategy:
        cfg.override("splits.strategy", args.strategy)
    _print(stage_splits(cfg))
    return 0


def cmd_reports(args, cfg) -> int:
    from .pipeline import stage_reports

    _print(stage_reports(cfg))
    return 0


def cmd_export(args, cfg) -> int:
    from .pipeline import stage_export

    _print(stage_export(cfg))
    return 0


def cmd_speakers(args, cfg) -> int:
    from .pipeline import stage_speakers

    _print(stage_speakers(cfg))
    return 0


def cmd_apply_review(args, cfg) -> int:
    from .pipeline import stage_apply_review

    _print(stage_apply_review(cfg, args.decisions))
    return 0


def cmd_prompt_sheet(args, cfg) -> int:
    from .collect.recording import build_prompt_sheet, load_prompt_pool

    pool_path = Path(args.prompts) if args.prompts else (
        cfg.config_dir.parent / "resources" / "seed_prompts.csv")
    if not pool_path.exists():
        LOG.error("jeu de prompts introuvable : %s", pool_path)
        return 2
    prompts = load_prompt_pool(pool_path)
    out_dir = ensure_dir(cfg.path("raw_recordings"))
    path = build_prompt_sheet(args.speaker, prompts, out_dir, n_prompts=args.n)
    _print({"prompts": str(path), "n": args.n})
    return 0


def cmd_add_speaker(args, cfg) -> int:
    from .collect.recording import build_speaker_card

    info = {
        "gender": args.gender,
        "age_range": args.age_range,
        "dialect_region": args.region,
        "language": args.language,
        "voice_type": args.voice_type,
        "speech_style": args.style,
        "recording_environment": args.environment,
        "microphone": args.microphone,
        "consent_status": args.consent_status,
        "consent_reference": args.consent_ref,
        "can_publish": args.can_publish,
        "can_commercialize": args.can_commercialize,
    }
    info = {k: v for k, v in info.items() if v}
    row = build_speaker_card(args.speaker, info, cfg.path("processed"))
    _print(row)
    return 0


def cmd_consent(args, cfg) -> int:
    from .collect.recording import render_consent

    text = render_consent(
        args.speaker,
        args.consent_ref,
        scope=args.scope,
        can_publish=args.can_publish,
        can_commercialize=args.can_commercialize,
        out_dir=cfg.path("raw_recordings"),
    )
    if not args.quiet:
        print(text)
    return 0


def cmd_validate_session(args, cfg) -> int:
    from .collect.recording import validate_recording_session

    raw_dir = cfg.path("raw_recordings") / args.speaker
    prompts = raw_dir / f"prompts_{args.speaker}.csv"
    if not prompts.exists():
        prompts = Path(args.prompts)
    if not prompts.exists():
        LOG.error("fiche de prompts introuvable pour %s", args.speaker)
        return 2
    _print(validate_recording_session(args.speaker, prompts, raw_dir))
    return 0


def cmd_run_all(args, cfg) -> int:
    from . import pipeline as P

    steps = [
        ("normalize", lambda: P.stage_normalize(cfg)),
        ("process_audio", lambda: P.stage_process_audio(cfg)),
        ("align", lambda: P.stage_align(cfg)),
        ("dedup", lambda: P.stage_dedup(cfg)),
        ("filter", lambda: P.stage_filter(cfg)),
        ("splits", lambda: P.stage_splits(cfg)),
        ("speakers", lambda: P.stage_speakers(cfg)),
        ("reports", lambda: P.stage_reports(cfg)),
        ("export", lambda: P.stage_export(cfg)),
    ]
    results = {}
    for name, fn in steps:
        LOG.info("=== étape : %s ===", name)
        results[name] = fn()
    _print(results)
    return 0


def cmd_sources(args, cfg) -> int:
    srcs = load_sources(cfg).get("sources", [])
    if args.json:
        _print(srcs)
        return 0
    print(f"{'id':28} {'kind':16} {'license':22} {'redist':7} status")
    for s in srcs:
        print(f"{s.get('id',''):28} {s.get('kind',''):16} {s.get('license',''):22} "
              f"{str(s.get('redistribution_ok')):7} {s.get('status','')}")
    return 0


# --------------------------------------------------------------------------- #
# Acquisition : ingestion d'enregistrements humains réels
# --------------------------------------------------------------------------- #
def cmd_ingest(args, cfg) -> int:
    from .collect.ingest import ingest
    from .transcribe import Transcriber

    speakers = {r.get("speaker_id"): r for r in read_csv(cfg.path("speakers"))}
    transcriber = None
    if not args.no_asr:
        transcriber = Transcriber.create(backend=args.asr_backend, model=args.asr_model)

    report = ingest(
        Path(args.src),
        cfg.path("raw_recordings"),
        speaker_id=args.speaker,
        license_id=args.license,
        dialect_region=args.region,
        source_id=args.source_id,
        copy=not args.no_copy,
        transcriber=transcriber,
        quality_thresholds=cfg.section("audio"),
        speaker_cards=speakers,
    )
    _print(report.as_dict())
    if report.n_no_text:
        LOG.warning("%d fichier(s) sans texte : ils passent par l'ASR puis la revue humaine",
                    report.n_no_text)
    return 0


# --------------------------------------------------------------------------- #
# Acquisition : vérification des licences
# --------------------------------------------------------------------------- #
def cmd_verify_licenses(args, cfg) -> int:
    from .collect.licenses import (
        check_summary,
        load_verifications,
        run_auto_checks,
        save_verifications,
    )
    from .schema import QUALITY_COLUMNS  # noqa: F401

    sources = load_sources(cfg).get("sources", [])
    if args.source:
        sources = [s for s in sources if s["id"] in args.source]
    evidence_dir = cfg.path("reports") / "license_evidence"
    checks = run_auto_checks(sources, cfg.config_dir, evidence_dir)

    rows = [c.as_dict() for c in checks]
    out = cfg.path("reports") / "license_verification.csv"
    write_csv(out, rows)

    # on pré-remplit le registre de validation avec un statut « pending »
    data = load_verifications(cfg.config_dir)
    for c in checks:
        entry = data["verifications"].get(c.source_id, {})
        detected = c.detected[0] if c.detected else ""
        entry.setdefault("status", "pending")
        entry.update({
            "declared_license": c.declared_license,
            "license_url": c.license_url,
            "auto_check": c.status,
            "auto_detected": detected,
            "auto_checked_at": c.checked_at,
            "auto_message": c.message,
            "evidence": f"reports/license_evidence/{c.source_id}_auto.json",
        })
        data["verifications"][c.source_id] = entry
    save_verifications(cfg.config_dir, data)

    _print({
        "n_checked": len(checks),
        "summary": check_summary(checks),
        "report": str(out),
        "registre": str(cfg.config_dir / "licenses_verified.yaml"),
        "next_step": "vérifier chaque source à la main puis passer status à 'confirmed'",
    })
    return 0


def cmd_record_license(args, cfg) -> int:
    from .collect.licenses import record_verification

    entry = record_verification(
        cfg.config_dir,
        args.source,
        status=args.status,
        license_id=args.license,
        license_url=args.license_url,
        verified_by=args.verified_by,
        note=args.note,
        evidence=args.evidence,
        evidence_dir=cfg.path("reports") / "license_evidence",
    )
    _print(entry)
    return 0


def cmd_licenses_status(args, cfg) -> int:
    from .collect.licenses import load_verifications

    data = load_verifications(cfg.config_dir)
    verifs = data.get("verifications", {})
    sources = load_sources(cfg).get("sources", [])
    print(f"{'source_id':30} {'status':12} {'declared':22} {'auto':12} verified_by")
    for s in sources:
        sid = s.get("id", "")
        v = verifs.get(sid, {})
        print(f"{sid:30} {v.get('status','pending'):12} {s.get('license',''):22} "
              f"{v.get('auto_check','-'):12} {v.get('verified_by','-')}")
    return 0



# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    # options globaux acceptés avant OU après la sous-commande
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=argparse.SUPPRESS,
                        help="chemin vers le fichier de configuration YAML")
    common.add_argument("--root", default=argparse.SUPPRESS,
                        help="racine du dataset (défaut: <projet>/data)")

    p = argparse.ArgumentParser(
        prog="darija_tts",
        description="Pipeline de construction d'un dataset TTS en darija marocaine",
    )
    p.add_argument("--config", help="chemin vers le fichier de configuration YAML")
    p.add_argument("--root", help="racine du dataset (défaut: <projet>/data)")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name: str, help_: str = "", **kwargs: Any) -> argparse.ArgumentParser:
        kwargs.setdefault("help", help_)
        return sub.add_parser(name, parents=[common], **kwargs)

    s = add("init", "crée la structure de dossiers")
    s.set_defaults(func=cmd_init)

    s = add("collect-web", "collecte de texte en darija (web)")
    s.add_argument("--source", default="wiki_ary", help="id de source (configs/sources.yaml)")
    s.add_argument("--url", action="append", help="URL à visiter (répétable)")
    s.add_argument("--urls", help="fichier texte avec une URL par ligne")
    s.add_argument("--sitemap", help="sitemap XML a explorer (recommande)")
    s.add_argument("--limit", type=int, help="nombre maximum de pages par domaine")
    s.set_defaults(func=cmd_collect_web)

    s = add("import-public", help="import d'un dataset public")
    s.add_argument("--source", required=True, help="id de source")
    s.add_argument("--max-samples", type=int)
    s.add_argument("--text-field", default="text")
    s.add_argument("--audio-field", default="audio")
    s.set_defaults(func=cmd_import_public)

    s = add("normalize", help="normalise le texte de toutes les sources")
    s.set_defaults(func=cmd_normalize)

    s = add("process-audio", help="normalise les audios + métriques qualité")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(func=cmd_process_audio)

    s = add("transcribe", help="transcription ASR des audios sans texte")
    s.add_argument("--backend", default="auto", choices=["auto", "faster-whisper", "transformers", "none"])
    s.add_argument("--model", default="large-v3")
    s.add_argument("--limit", type=int)
    s.add_argument("--all", action="store_true", help="retranscrire même ceux qui ont un texte")
    s.set_defaults(func=cmd_transcribe)

    s = add("align", help="alignement texte/audio + anomalies")
    s.set_defaults(func=cmd_align)

    s = add("dedup", help="déduplication multi-critères")
    s.add_argument("--dry-run", action="store_true", help="ne pas supprimer, juste rapporter")
    s.set_defaults(func=cmd_dedup)

    s = add("filter", help="filtrage final des échantillons")
    s.set_defaults(func=cmd_filter)

    s = add("splits", help="construction train/validation/test")
    s.add_argument("--strategy", choices=["speaker_disjoint", "utterance_random", "hybrid"])
    s.set_defaults(func=cmd_splits)

    s = add("reports", help="statistiques, diversité, file de revue")
    s.set_defaults(func=cmd_reports)

    s = add("speakers", help="met à jour speakers.csv")
    s.set_defaults(func=cmd_speakers)

    s = add("export", help="export du dataset TTS final")
    s.set_defaults(func=cmd_export)

    s = add("apply-review", help="applique les décisions de revue humaine")
    s.add_argument("--decisions", help="review_decisions.csv")
    s.set_defaults(func=cmd_apply_review)

    s = add("prompt-sheet", help="génère une fiche de lecture pour un locuteur")
    s.add_argument("--speaker", required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--prompts", help="jeu de prompts personnalisé")
    s.set_defaults(func=cmd_prompt_sheet)

    s = add("add-speaker", help="enregistre/actualise la fiche d'un locuteur")
    s.add_argument("--speaker", required=True)
    s.add_argument("--gender", choices=["male", "female", "child", "unspecified"])
    s.add_argument("--age-range")
    s.add_argument("--region")
    s.add_argument("--language", default="ary")
    s.add_argument("--voice-type")
    s.add_argument("--style")
    s.add_argument("--environment")
    s.add_argument("--microphone")
    s.add_argument("--consent-status", default="pending")
    s.add_argument("--consent-ref")
    s.add_argument("--can-publish", default="no")
    s.add_argument("--can-commercialize", default="no")
    s.set_defaults(func=cmd_add_speaker)

    s = add("consent", help="génère le formulaire de consentement")
    s.add_argument("--speaker", required=True)
    s.add_argument("--consent-ref", default="CONSENT-0001")
    s.add_argument("--scope", default="recherche et développement non commercial")
    s.add_argument("--can-publish", default="non (corpus interne)")
    s.add_argument("--can-commercialize", default="non")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_consent)

    s = add("validate-session", help="vérifie la complétude d'une session")
    s.add_argument("--speaker", required=True)
    s.add_argument("--prompts")
    s.set_defaults(func=cmd_validate_session)

    s = add("sources", help="liste les sources autorisées et leurs licences")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_sources)

    s = add("run-all", help="enchaîne les étapes disponibles")
    s.set_defaults(func=cmd_run_all)

    # --- acquisition : enregistrements humains réels ------------------------ #
    s = add("ingest", help="ingère un dossier d'enregistrements humains réels")
    s.add_argument("--src", required=True, help="dossier contenant les audios")
    s.add_argument("--speaker", help="forcer un speaker_id (sinon détection auto)")
    s.add_argument("--license", default="consented")
    s.add_argument("--region", default="unknown", help="région / variété de darija")
    s.add_argument("--source-id", default="recording")
    s.add_argument("--no-asr", action="store_true", help="ne pas transcrire automatiquement")
    s.add_argument("--no-copy", action="store_true", help="ne pas copier les fichiers")
    s.add_argument("--asr-backend", default="auto",
                   choices=["auto", "faster-whisper", "transformers", "none"])
    s.add_argument("--asr-model", default="large-v3")
    s.set_defaults(func=cmd_ingest)

    # --- acquisition : vérification des licences --------------------------- #
    s = add("verify-licenses", help="contrôle automatique des licences des sources")
    s.add_argument("--source", action="append", help="limiter à une source (répétable)")
    s.set_defaults(func=cmd_verify_licenses)

    s = add("record-license", help="enregistre la validation humaine d'une licence")
    s.add_argument("--source", required=True)
    s.add_argument("--status", default="confirmed",
                   choices=["confirmed", "rejected", "pending"])
    s.add_argument("--license", default="")
    s.add_argument("--license-url", default="")
    s.add_argument("--verified-by", default="")
    s.add_argument("--note", default="")
    s.add_argument("--evidence", default="")
    s.set_defaults(func=cmd_record_license)

    s = add("licenses-status", help="état de la validation des licences")
    s.set_defaults(func=cmd_licenses_status)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    # Windows : la console est souvent en cp1252 -> l'arabe ne s'affiche pas.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.root)
    return args.func(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
