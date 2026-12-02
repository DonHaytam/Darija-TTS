"""Moteur du pipeline : chaque étape lit metadata.csv, l'enrichit, l'écrit.

Étapes :
  init -> collect_web / import_public -> normalize -> process_audio
       -> transcribe -> align -> dedup -> filter -> splits -> reports -> export
"""
from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .audio.io import AudioError, convert_with_ffmpeg, probe, standardize
from .audio.quality import analyze_file
from .align.checks import align_sample
from .collect.public import PublicSource
from .collect.recording import build_prompt_sheet, build_speaker_card, validate_recording_session
from .collect.web import WebTextCollector
from .config import Config, load_sources, relative_to_root
from .dedup.dedup import Deduplicator, audio_md5_of
from .schema import METADATA_COLUMNS, QUALITY_COLUMNS, REVIEW_COLUMNS, SPEAKER_COLUMNS
from .splits.make_splits import check_leakage, make_splits
from .stats.diversity import classify_formality, compute_diversity, has_number, statistics_rows
from .text.normalize import load_variant_table, normalize_text
from .utils import LOG, ensure_dir, read_csv, read_json, write_csv, write_json

# --------------------------------------------------------------------------- #
# Helpers metadata
# --------------------------------------------------------------------------- #
def metadata_path(cfg: Config) -> Path:
    return cfg.path("metadata")


def load_metadata(cfg: Config) -> List[Dict[str, Any]]:
    rows = read_csv(metadata_path(cfg))
    for row in rows:
        row.setdefault("id", "")
    return rows


def save_metadata(cfg: Config, rows: Sequence[Dict[str, Any]]) -> Path:
    path = metadata_path(cfg)
    ordered = []
    for row in rows:
        ordered.append({col: row.get(col, "") for col in METADATA_COLUMNS})
    write_csv(path, ordered, METADATA_COLUMNS)
    return path


def _upsert(rows: List[Dict[str, Any]], new_rows: Iterable[Dict[str, Any]]) -> None:
    index = {r.get("id"): r for r in rows}
    for row in new_rows:
        rid = row.get("id")
        if rid in index:
            index[rid].update({k: v for k, v in row.items() if v not in ("", None)})
        else:
            index[rid] = row
    rows[:] = list(index.values())


# --------------------------------------------------------------------------- #
# Étape 0 : structure
# --------------------------------------------------------------------------- #
def stage_init_dirs(cfg: Config) -> Dict[str, Any]:
    created = []
    for key in ("raw_recordings", "raw_public", "raw_web", "raw_synthetic",
                "processed", "processed_audio", "splits_dir", "reports"):
        p = cfg.path(key)
        ensure_dir(p)
        created.append(str(p))
    ensure_dir(cfg.path("processed_audio"))
    return {"created": created}


# --------------------------------------------------------------------------- #
# Étape 1 : collecte web
# --------------------------------------------------------------------------- #
def stage_collect_web(
    cfg: Config,
    urls: Sequence[str],
    source_id: str = "wiki_ary",
    limit: Optional[int] = None,
    sitemap: Optional[str] = None,
) -> Dict[str, Any]:
    sources = {s["id"]: s for s in load_sources(cfg).get("sources", [])}
    meta = sources.get(source_id, {"id": source_id, "license": "unknown"})
    out_dir = ensure_dir(cfg.path("raw_web"))
    collector = WebTextCollector(cfg.section("web"), out_dir, meta)
    if sitemap:
        collector.crawl_sitemap(sitemap, max_pages=limit)
    elif urls:
        collector.crawl(urls, max_pages=limit)
    path = collector.save(f"web_{source_id}.csv")
    return {"n_phrases": len(collector.rows), "path": str(path),
            "source": source_id, "sitemap": sitemap or ""}


# --------------------------------------------------------------------------- #
# Étape 2 : import d'un dataset public
# --------------------------------------------------------------------------- #
def stage_import_public(cfg: Config, source_id: str, **kwargs: Any) -> Dict[str, Any]:
    from .collect.public import import_hf_dataset, import_local_dataset

    sources = {s["id"]: s for s in load_sources(cfg).get("sources", [])}
    if source_id not in sources:
        raise KeyError(f"source inconnue : {source_id} (voir configs/sources.yaml)")
    raw = sources[source_id]
    src = PublicSource.from_dict(raw)
    dest = cfg.path("raw_public")
    if raw.get("access") == "huggingface":
        rows = import_hf_dataset(src, dest, **kwargs)
    else:
        local_dir = Path(raw.get("local_path") or (dest / source_id))
        rows = import_local_dataset(src, local_dir, dest, **kwargs)
    return {"n_samples": len(rows), "source": source_id}


# --------------------------------------------------------------------------- #
# Étape 3 : normalisation
# --------------------------------------------------------------------------- #
def _iter_raw_manifests(cfg: Config) -> List[Tuple[Path, Dict[str, Any]]]:
    out: List[Tuple[Path, Dict[str, Any]]] = []
    raw = cfg.root / "raw"

    rec_manifest = raw / "recordings" / "manifest.csv"
    if rec_manifest.exists():
        out.append((rec_manifest, {"source": "recording", "data_type": "human_recording"}))

    web_dir = raw / "web"
    if web_dir.exists():
        for csv_path in sorted(web_dir.glob("*.csv")):
            out.append((csv_path, {"source": "web", "data_type": "web_text"}))

    pub_dir = raw / "public_datasets"
    if pub_dir.exists():
        for csv_path in sorted(pub_dir.glob("*/manifest.csv")):
            out.append((csv_path, {"source": csv_path.parent.name, "data_type": "public_dataset"}))

    syn_dir = raw / "synthetic"
    if syn_dir.exists():
        for csv_path in sorted(syn_dir.glob("*/manifest.csv")):
            out.append((csv_path, {"source": csv_path.parent.name, "data_type": "synthetic_tts"}))

    web_root = cfg.path("raw_web")
    for csv_path in sorted(web_root.glob("*.csv")) if web_root.exists() else []:
        if csv_path not in [p for p, _ in out]:
            out.append((csv_path, {"source": "web", "data_type": "web_text"}))
    return out


def stage_normalize(cfg: Config) -> Dict[str, Any]:
    """Construit metadata.csv : normalise le texte de toutes les sources brutes."""
    norm_cfg = cfg.section("normalization")
    # table de variantes explicites (canonical <-> graphies équivalentes)
    variant_path = norm_cfg.get("variant_table") or str(
        cfg.config_dir.parent / "resources" / "darija_variants.csv")
    n_variants = load_variant_table(variant_path)
    if n_variants:
        LOG.info("table de variantes chargée : %d entrées (%s)", n_variants, variant_path)

    rows: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    for manifest_path, defaults in _iter_raw_manifests(cfg):
        raw_rows = read_csv(manifest_path)
        for raw in raw_rows:
            rid = raw.get("id") or ""
            if not rid:
                continue
            if rid in seen_ids:
                rid = f"{rid}__{manifest_path.parent.name}"
            seen_ids.add(rid)

            original = raw.get("text_original") or raw.get("text") or ""
            norm = normalize_text(original, norm_cfg)
            audio_local = (
                raw.get("audio_path_local")
                or raw.get("audio_path")
                or raw.get("audio")
                or ""
            )
            row: Dict[str, Any] = {
                "id": rid,
                "text_original": norm.text_original,
                "text_normalized": norm.text_normalized,
                "text_tts": norm.text_tts,
                "text_arabizi": norm.text_arabizi,
                "text_key": norm.text_key,
                "text_key_roman": norm.text_key_roman,
                "script": norm.script,
                "norm_confidence": norm.norm_confidence,
                "language": raw.get("language") or "ary",
                "dialect": raw.get("dialect") or "moroccan_darija",
                "dialect_region": raw.get("dialect_region") or "unknown",
                "speaker_id": raw.get("speaker_id") or "",
                "gender": raw.get("gender") or "",
                "consent_status": raw.get("consent_status") or "",
                "num_speakers": raw.get("num_speakers") or "",
                "overlap_ratio": raw.get("overlap_ratio") or "",
                "asr_usability_score": raw.get("asr_usability_score") or "",
                "tts_ready": raw.get("tts_ready") or "",
                "source": raw.get("source") or defaults.get("source", "unknown"),
                "source_detail": raw.get("source_detail") or str(manifest_path.parent.name),
                "source_url": raw.get("source_url") or raw.get("url") or "",
                "data_type": raw.get("data_type") or defaults.get("data_type", "unknown"),
                "is_synthetic": "true" if (raw.get("data_type") or defaults.get("data_type")) == "synthetic_tts" else "false",
                "license": raw.get("license") or "unknown",
                "license_url": raw.get("license_url") or "",
                "license_verified": raw.get("license_verified") or "false",
                "attribution_required": raw.get("attribution_required") or "",
                "attribution_text": raw.get("attribution_text") or "",
                "transcription_source": raw.get("transcription_source") or "",
                "transcription_quality": raw.get("transcription_quality") or "",
                "style": raw.get("style") or "",
                "speech_style": raw.get("speech_style") or "",
                "notes": raw.get("notes") or "",
                "review_status": raw.get("review_status") or "",
                "review_flags": ";".join(norm.flags),
                "audio_path_local": audio_local,
                "audio_md5": raw.get("audio_md5") or "",
            }
            # le chemin audio peut être absolu ou relatif au manifest
            if audio_local and not Path(audio_local).exists():
                candidate = manifest_path.parent / audio_local
                if candidate.exists():
                    row["audio_path_local"] = str(candidate)
            rows.append(row)

    # conservation des colonnes d'audio brutes non standardisées
    save_metadata(cfg, rows)
    return {"n_rows": len(rows), "path": str(metadata_path(cfg))}


# --------------------------------------------------------------------------- #
# Étape 4 : traitement audio
# --------------------------------------------------------------------------- #
def stage_process_audio(cfg: Config, overwrite: bool = False) -> Dict[str, Any]:
    """Normalise les audios vers WAV mono et calcule les métriques de qualité."""
    rows = load_metadata(cfg)
    audio_cfg = cfg.section("audio")
    out_root = cfg.path("processed_audio")
    ensure_dir(out_root)

    n_ok = n_skip = n_err = 0
    quality_rows: List[Dict[str, Any]] = []

    for row in rows:
        src = row.get("audio_path_local") or row.get("audio_path") or ""
        if not src:
            row["audio_quality"] = "no_audio"
            row["audio_quality_flags"] = "audio_missing"
            n_skip += 1
            continue
        src_path = Path(src)
        if not src_path.exists():
            row["audio_quality"] = "no_audio"
            row["audio_quality_flags"] = "audio_missing"
            n_err += 1
            continue

        spk = row.get("speaker_id") or "unknown"
        spk_dir = out_root / spk
        ensure_dir(spk_dir)
        dst = spk_dir / f"{row['id']}.wav"

        if dst.exists() and not overwrite:
            row["audio_path"] = relative_to_root(cfg, dst)
        else:
            try:
                if src_path.suffix.lower() not in (".wav", ".wave"):
                    tmp = spk_dir / f"{row['id']}.tmp.wav"
                    if not convert_with_ffmpeg(src_path, tmp, int(audio_cfg.get("target_sample_rate", 22050))):
                        raise AudioError("conversion ffmpeg impossible")
                    src_path = tmp
                standardize(
                    src_path,
                    dst,
                    target_sr=int(audio_cfg.get("target_sample_rate", 22050)),
                    apply_loudness=bool(audio_cfg.get("apply_loudness_normalization", True)),
                    trim=bool(audio_cfg.get("trim_leading_trailing_silence", True)),
                    silence_threshold_dbfs=float(audio_cfg.get("silence_trim_dbfs", -40.0)),
                    target_rms_dbfs=float(audio_cfg.get("target_rms_dbfs", -20.0)),
                    peak_ceiling_dbfs=float(audio_cfg.get("peak_ceiling_dbfs", -1.0)),
                    bit_depth=int(audio_cfg.get("target_bit_depth", 16)),
                )
                row["audio_path"] = relative_to_root(cfg, dst)
                n_ok += 1
            except Exception as exc:
                LOG.warning("standardisation impossible pour %s : %s", src_path, exc)
                row["audio_quality"] = "poor"
                row["audio_quality_flags"] = f"processing_error:{exc}"[:120]
                n_err += 1
                continue

        q = analyze_file(dst, audio_cfg)
        row.update(
            {
                "duration": q.metrics.get("duration", ""),
                "sample_rate": q.metrics.get("sample_rate", ""),
                "channels": q.metrics.get("channels", ""),
                "num_samples": q.metrics.get("num_samples", ""),
                "audio_quality": q.label,
                "audio_quality_flags": ";".join(q.flags),
            }
        )
        if not row.get("audio_md5"):
            row["audio_md5"] = audio_md5_of(dst) or ""
        for check in q.checks:
            quality_rows.append(
                {
                    "id": row["id"],
                    "stage": "audio_quality",
                    "check": check.name,
                    "severity": check.severity,
                    "value": check.value,
                    "threshold": check.threshold,
                    "message": check.message,
                    "auto_action": check.action,
                    "needs_human_review": "true" if check.severity in ("error", "block") else "false",
                }
            )

    save_metadata(cfg, rows)
    report_path = cfg.path("reports") / "quality_report.csv"
    ensure_dir(report_path.parent)
    write_csv(report_path, quality_rows, QUALITY_COLUMNS)
    return {"n_processed": n_ok, "n_skipped": n_skip, "n_errors": n_err,
            "quality_report": str(report_path)}


# --------------------------------------------------------------------------- #
# Étape 5 : transcription ASR
# --------------------------------------------------------------------------- #
def stage_transcribe(
    cfg: Config,
    backend: str = "auto",
    model: str = "large-v3",
    only_missing: bool = True,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    from .transcribe import Transcriber

    rows = load_metadata(cfg)
    transcriber = Transcriber.create(backend=backend, model_name=model)
    if not transcriber.available:
        return {"n_transcribed": 0, "warning": "aucun backend ASR disponible"}

    targets = []
    for row in rows:
        if only_missing and (row.get("text_normalized") or "").strip():
            continue
        p = row.get("audio_path") or ""
        full = cfg.root / p if p else None
        if full and full.exists():
            targets.append(row)
    if limit:
        targets = targets[:limit]

    for i, row in enumerate(targets, 1):
        full = cfg.root / row["audio_path"]
        res = transcriber.transcribe(full)
        row["asr_transcript"] = res.get("text", "")
        row["transcription_source"] = f"asr:{transcriber.backend}:{model}"
        row["transcription_quality"] = "asr_unverified" if res.get("status") == "ok" else "failed"
        if i % 25 == 0:
            LOG.info("transcription %d/%d", i, len(targets))
    save_metadata(cfg, rows)
    return {"n_transcribed": len(targets), "backend": transcriber.backend}


# --------------------------------------------------------------------------- #
# Étape 6 : alignement texte / audio
# --------------------------------------------------------------------------- #
def stage_align(cfg: Config) -> Dict[str, Any]:
    rows = load_metadata(cfg)
    align_cfg = cfg.section("alignment")
    quality_rows: List[Dict[str, Any]] = []
    flags_counter: Counter = Counter()

    for row in rows:
        text = row.get("text_normalized") or row.get("text_original") or ""
        duration = float(row.get("duration") or 0.0)
        asr_text = row.get("asr_transcript") or ""

        # texte sans audio / audio sans texte
        if not text:
            row["review_flags"] = ";".join(filter(None, [row.get("review_flags", ""), "audio_without_text"]))
            flags_counter["audio_without_text"] += 1
        if not row.get("audio_path"):
            row["review_flags"] = ";".join(filter(None, [row.get("review_flags", ""), "text_without_audio"]))
            flags_counter["text_without_audio"] += 1

        res = align_sample(text, duration, asr_text, align_cfg)
        row["align_score"] = res.align_score
        row["align_flags"] = ";".join(res.flags)
        if res.flags:
            existing = [f for f in (row.get("review_flags") or "").split(";") if f]
            row["review_flags"] = ";".join(sorted(set(existing + res.flags)))
        for flag in res.flags:
            flags_counter[flag] += 1

        if not row.get("transcription_quality"):
            row["transcription_quality"] = (
                "human_read" if row.get("data_type") in ("human_recording", "web_text") else "unknown"
            )

        # score → qualité de transcription
        if row.get("transcription_quality") == "asr_unverified":
            row["transcription_quality"] = (
                "asr_verified" if res.align_score >= 0.75 else "asr_suspect"
            )

        quality_rows.append(
            {
                "id": row["id"],
                "stage": "alignment",
                "check": "align_score",
                "severity": "info" if res.align_score >= 0.7 else "warn",
                "value": res.align_score,
                "threshold": 0.7,
                "message": ";".join(res.flags),
                "auto_action": "keep" if res.align_score >= 0.7 else "review",
                "needs_human_review": "true" if res.needs_review else "false",
            }
        )

    save_metadata(cfg, rows)
    report_path = cfg.path("reports") / "quality_report.csv"
    existing = read_csv(report_path)
    write_csv(report_path, existing + quality_rows, QUALITY_COLUMNS)
    return {"n_rows": len(rows), "flags": dict(flags_counter)}


# --------------------------------------------------------------------------- #
# Étape 7 : déduplication
# --------------------------------------------------------------------------- #
def stage_dedup(cfg: Config, apply: bool = True) -> Dict[str, Any]:
    """Déduplication multi-critères.

    POLITIQUE (importante pour un corpus TTS multi-locuteurs) :
      * **même audio** (empreinte identique ou quasi identique) → doublon dur,
        on ne garde qu'un exemplaire ;
      * **même texte + même locuteur** → doublon dur ;
      * **même texte + locuteurs différents** → ce n'est PAS un doublon : c'est
        une donnée multi-locuteur utile à l'entraînement. On la conserve, mais
        on plafonne le nombre d'occurrences d'une même phrase
        (`dedup.max_phrase_occurrences`) en privilégiant la diversité des voix ;
      * **texte sans audio** (corpus web) → doublon dur, on déduplique ;
      * **quasi-doublon de texte** avec le même locuteur → doublon dur.
    """
    rows = load_metadata(cfg)
    dedup_cfg = cfg.section("dedup")
    max_occ = int(dedup_cfg.get("max_phrase_occurrences", 5))
    deduper = Deduplicator(dedup_cfg)
    speaker_of = {r["id"]: (r.get("speaker_id") or "") for r in rows}

    for row in rows:
        text = row.get("text_normalized") or row.get("text_original") or ""
        audio = row.get("audio_path") or ""
        full = cfg.root / audio if audio else None
        deduper.add(
            row["id"],
            text,
            row.get("text_key") or "",
            row.get("text_key_roman") or "",
            audio_path=str(full) if full and full.exists() else None,
            source=row.get("source") or "",
            audio_md5=row.get("audio_md5") or None,
            speaker_id=speaker_of.get(row["id"], ""),
        )

    result = deduper.run()

    drop_ids: set[str] = set()
    kept_groups: List[Dict[str, Any]] = []
    for group in result.groups:
        members = group.member_ids
        speakers = {speaker_of.get(m, "") for m in members}
        has_audio = [m for m in members if any(
            r.get("audio_path") for r in rows if r["id"] == m)]
        same_speaker = len(speakers) == 1
        hard = group.reason.startswith("identical_audio") or group.reason.startswith("similar_audio")
        text_only = not has_audio

        if hard:
            decision = "drop"
        elif text_only:
            decision = "drop"
        elif same_speaker:
            decision = "drop"
        else:
            decision = "keep_all"          # même phrase, voix différentes
        kept_groups.append({**group.as_dict(), "decision": decision})

        if decision == "drop":
            drop_ids.update(members[1:])
        elif decision == "keep_all" and len(members) > max_occ:
            # plafond d'occurrences : on garde une occurrence par locuteur
            # (dans l'ordre du groupe), puis on complète.
            seen_spk: set[str] = set()
            keep: List[str] = []
            for m in members:
                spk = speaker_of.get(m, "")
                if spk and spk in seen_spk:
                    continue
                keep.append(m)
                if spk:
                    seen_spk.add(spk)
                if len(keep) >= max_occ:
                    break
            drop_ids.update(set(members) - set(keep))
            kept_groups[-1]["decision"] = "keep_capped"
            kept_groups[-1]["kept_ids"] = ";".join(keep)

    if not apply:
        drop_ids = set()

    for row in rows:
        if row["id"] in drop_ids:
            existing = [f for f in (row.get("review_flags") or "").split(";") if f]
            row["review_flags"] = ";".join(sorted(set(existing + ["duplicate"])))
            row["review_status"] = "dropped_duplicate"
        elif any(g.get("decision") == "keep_all" and row["id"] in g["member_ids"].split(";")
                 for g in kept_groups):
            existing = [f for f in (row.get("review_flags") or "").split(";") if f]
            row["review_flags"] = ";".join(sorted(set(existing + ["repeated_prompt_multispeaker"])))

    save_metadata(cfg, rows)
    report = cfg.path("reports") / "duplicates.csv"
    ensure_dir(report.parent)
    write_csv(report, kept_groups)

    kept = len(rows) - len(drop_ids)
    return {"n_groups": len(result.groups), "n_dropped": len(drop_ids), "n_kept": kept,
            "report": str(report)}


# --------------------------------------------------------------------------- #
# Étape 8 : filtrage
# --------------------------------------------------------------------------- #
def stage_filter(cfg: Config) -> Dict[str, Any]:
    rows = load_metadata(cfg)
    audio_cfg = cfg.section("audio")
    min_dur = float(audio_cfg.get("min_duration", 0.6))
    max_dur = float(audio_cfg.get("max_duration", 20.0))
    min_chars = 3
    max_chars = 400

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    reasons: Counter = Counter()

    for row in rows:
        reason = ""
        if row.get("review_status") in ("dropped_duplicate", "rejected"):
            reason = "duplicate_or_rejected"
        elif not (row.get("text_normalized") or "").strip():
            reason = "empty_text"
        elif not (row.get("audio_path") or "").strip():
            reason = "no_audio"
        else:
            try:
                dur = float(row.get("duration") or 0)
            except (TypeError, ValueError):
                dur = 0.0
            if dur < min_dur or dur > max_dur:
                reason = "duration_out_of_range"
            elif len(row.get("text_normalized") or "") < min_chars:
                reason = "text_too_short"
            elif len(row.get("text_normalized") or "") > max_chars:
                reason = "text_too_long"
            elif row.get("audio_quality") == "poor":
                reason = "audio_quality_poor"
        if reason:
            reasons[reason] += 1
            dropped.append({"id": row["id"], "reason": reason,
                            "text_original": row.get("text_original", ""),
                            "source": row.get("source", ""),
                            "data_type": row.get("data_type", "")})
        else:
            kept.append(row)

    save_metadata(cfg, kept)
    out = cfg.path("reports") / "filtered_out.csv"
    ensure_dir(out.parent)
    write_csv(out, dropped)

    # -- corpus texte seul (web) : conservé séparément, il sert de banque de
    #    prompts pour les sessions d'enregistrement et d'évaluation NLU.
    text_corpus = [r for r in rows if not (r.get("audio_path") or "").strip()
                   and (r.get("text_normalized") or "").strip()]
    text_dir = ensure_dir(cfg.path("processed") / "text_corpus")
    write_csv(
        text_dir / "darija_text.csv",
        [
            {
                "id": r["id"],
                "text_original": r.get("text_original", ""),
                "text_normalized": r.get("text_normalized", ""),
                "text_tts": r.get("text_tts", ""),
                "text_arabizi": r.get("text_arabizi", ""),
                "text_key": r.get("text_key", ""),
                "script": r.get("script", ""),
                "source": r.get("source", ""),
                "source_url": r.get("source_url", ""),
                "license": r.get("license", ""),
                "data_type": r.get("data_type", ""),
            }
            for r in text_corpus
        ],
    )

    return {"n_kept": len(kept), "n_dropped": len(dropped),
            "n_text_only": len(text_corpus), "reasons": dict(reasons)}


# --------------------------------------------------------------------------- #
# Étape 9 : splits
# --------------------------------------------------------------------------- #
def stage_splits(cfg: Config) -> Dict[str, Any]:
    rows = load_metadata(cfg)
    split_cfg = cfg.section("splits")
    result = make_splits(rows, split_cfg)

    for row in rows:
        row["split"] = result.assignments.get(row["id"], "train")

    leakage = check_leakage(rows, split_cfg)
    save_metadata(cfg, rows)

    splits_dir = cfg.path("splits_dir")
    ensure_dir(splits_dir)
    for name in ("train", "validation", "test"):
        subset = [r for r in rows if r.get("split") == name]
        write_csv(splits_dir / f"{name}.csv", subset, METADATA_COLUMNS)

    write_json(cfg.path("reports") / "leakage_report.json", {
        "strategy": result.strategy,
        "counts": result.counts(),
        "speakers_per_split": result.speakers_per_split,
        "warnings": result.warnings,
        **leakage.as_dict(),
    })
    return {
        "strategy": result.strategy,
        "counts": result.counts(),
        "speakers_per_split": result.speakers_per_split,
        "leakage_ok": leakage.ok,
        "warnings": result.warnings,
    }


# --------------------------------------------------------------------------- #
# Étape 10 : rapports
# --------------------------------------------------------------------------- #
def stage_reports(cfg: Config) -> Dict[str, Any]:
    rows = load_metadata(cfg)
    div_cfg = cfg.section("diversity")

    # enrichissement des annotations linguistiques
    for row in rows:
        text = row.get("text_normalized") or ""
        row["formality"] = row.get("formality") or classify_formality(text, div_cfg)
        row["has_number"] = "true" if has_number(text) else "false"
        row["has_date"] = "true" if has_number(text) else "false"

    stats = compute_diversity(rows, div_cfg)
    reports_dir = cfg.path("reports")
    ensure_dir(reports_dir)
    write_csv(reports_dir / "dataset_statistics.csv", statistics_rows(stats))
    write_json(reports_dir / "diversity_report.json",
               {k: v for k, v in stats.items() if k not in ("per_speaker",)},
               )
    write_json(reports_dir / "per_speaker_stats.json", stats.get("per_speaker", {}))

    # file de revue humaine
    triggers = set(cfg.section("review").get("triggers", []))
    queue: List[Dict[str, Any]] = []
    for row in rows:
        issues = [f for f in (row.get("review_flags") or "").split(";") if f]
        issues += [f for f in (row.get("align_flags") or "").split(";") if f]
        issues = sorted(set(issues))
        if not issues:
            continue
        if triggers and not (set(issues) & triggers):
            continue
        queue.append(
            {
                "id": row["id"],
                "audio_path": row.get("audio_path", ""),
                "text_original": row.get("text_original", ""),
                "text_normalized": row.get("text_normalized", ""),
                "speaker_id": row.get("speaker_id", ""),
                "source": row.get("source", ""),
                "data_type": row.get("data_type", ""),
                "license": row.get("license", ""),
                "duration": row.get("duration", ""),
                "issues": ";".join(issues),
                "issue_count": len(issues),
                "priority": "high" if len(issues) >= 3 else ("medium" if len(issues) == 2 else "low"),
                "review_status": "pending",
                "reviewer": "",
                "review_notes": "",
            }
        )
    queue.sort(key=lambda q: (-q["issue_count"], q["id"]))
    write_csv(reports_dir / "review_queue.csv", queue, REVIEW_COLUMNS)

    save_metadata(cfg, rows)
    return {
        "n_samples": len(rows),
        "n_speakers": stats.get("n_speakers", 0),
        "n_review": len(queue),
        "stats": {k: v for k, v in stats.items() if isinstance(v, (int, float, bool))},
    }


# --------------------------------------------------------------------------- #
# Étape 11 : export final
# --------------------------------------------------------------------------- #
def stage_export(cfg: Config, fmt: str = "both") -> Dict[str, Any]:
    """Exporte le dataset TTS final (CSV + JSONL) et un manifest de licences."""
    rows = load_metadata(cfg)
    export_cfg = cfg.section("export")
    accepted_consent = set(export_cfg.get("accepted_consent_statuses", ["signed"]))
    require_consent = bool(export_cfg.get("require_signed_consent", True))
    exclude_synth = bool(export_cfg.get("exclude_synthetic", False))
    require_publish = bool(export_cfg.get("require_publish_allowed", False))
    # NOTE : la licence ne bloque plus l'export technique. On conserve
    # néanmoins le statut pour avertir et tracer la provenance.
    require_license = False
    require_tts_ready = bool(export_cfg.get("require_tts_ready", True))
    max_dur = float(export_cfg.get("max_utterance_duration", 15.0))

    # --- garde-fou consentement ------------------------------------------- #
    speaker_cards = {r.get("speaker_id"): r for r in read_csv(cfg.path("speakers"))}
    # --- garde-fou licence (sources externes uniquement) -------------------- #
    from .collect.licenses import load_verifications

    verifications = load_verifications(cfg.config_dir).get("verifications", {})
    registry = {s.get("id"): s for s in load_sources(cfg).get("sources", [])}
    gated_sources = {
        sid for sid, s in registry.items()
        if s.get("kind") in ("public_dataset", "web_speech", "web_text")
    }

    blocked: List[Dict[str, Any]] = []
    review_blocked: List[Dict[str, Any]] = []
    license_blocked: List[Dict[str, Any]] = []
    eligible: List[Dict[str, Any]] = []
    for row in rows:
        if not row.get("split"):
            continue
        spk = (row.get("speaker_id") or "").strip()
        card = speaker_cards.get(spk, {})
        reason = ""
        # --- garde-fou revue humaine -------------------------------------- #
        review_status = (row.get("review_status") or "").strip().lower()
        review_flags = (row.get("review_flags") or "").strip()
        if review_status != "approved":
            reason = "revue non approuvée (statut=" + (review_status or "vide") + ")"
        elif review_flags:
            reason = "flags de revue non résolus (" + review_flags + ")"
        if reason:
            review_blocked.append({
                "id": row["id"], "speaker_id": spk, "reason": reason,
                "source": row.get("source", ""), "data_type": row.get("data_type", ""),
                "review_status": row.get("review_status", ""),
                "review_flags": review_flags,
            })
            continue
        # le consentement individuel ne concerne que la parole humaine ;
        # les données synthétiques sont couvertes par leur licence.
        is_human = row.get("data_type") in ("human_recording", "web_speech")
        if require_consent and spk and is_human:
            status = (card.get("consent_status") or "unknown").lower()
            if status not in accepted_consent:
                reason = f"consentement non signé (statut={status})"
        if not reason and exclude_synth and row.get("is_synthetic") == "true":
            reason = "donnée synthétique exclue de l'export"
        if not reason and require_publish and spk:
            if (card.get("can_publish") or "").strip().lower() not in ("yes", "oui", "true"):
                reason = "diffusion publique non autorisée"
        if not reason and require_tts_ready and (row.get("tts_ready") or "").lower() == "false":
            reason = "segment non exploitable pour un TTS mono-voix (conversationnel)"
        if not reason:
            try:
                if float(row.get("duration") or 0) > max_dur:
                    reason = f"durée > {max_dur}s (segment trop long pour un utterance)"
            except (TypeError, ValueError):
                pass
        if reason:
            blocked.append({
                "id": row["id"], "speaker_id": spk, "reason": reason,
                "source": row.get("source", ""), "data_type": row.get("data_type", ""),
            })
            continue

        # licence : ne bloque plus l'export, mais on trace le statut pour
        # avertir et conserver la provenance.
        src_id = (row.get("source") or "").strip()
        v = verifications.get(src_id, {})
        lic_status = (v.get("status") or "").strip().lower()
        if not lic_status:
            lic_status = "confirmed" if str(row.get("license_verified", "")).lower() == "true" else "unknown"
        row["_license_status"] = lic_status
        eligible.append(row)

    write_csv(cfg.path("reports") / "review_blocked.csv", review_blocked)
    write_csv(cfg.path("reports") / "consent_blocked.csv", blocked)
    # rapport d'avertissement sur les licences non confirmées (nouveau, canonique)
    warned_sources = {}
    for row in eligible:
        st = row.get("_license_status", "unknown")
        if st != "confirmed":
            sid = (row.get("source") or "").strip()
            if sid not in warned_sources:
                reg = registry.get(sid, {})
                warned_sources[sid] = {
                    "source": sid,
                    "license": row.get("license", ""),
                    "license_url": row.get("license_url", ""),
                    "status": st,
                    "commercial_ok": reg.get("commercial_ok", ""),
                    "reason": "licence non confirmée (statut=" + st + ")",
                }
    write_csv(cfg.path("reports") / "license_warnings.csv", list(warned_sources.values()))
    # compatibilité ascendante : fichier historique, désormais vide
    write_csv(cfg.path("reports") / "license_blocked.csv", [])

    keep = eligible
    for row in keep:
        if not (row.get("attribution_required") or "").strip():
            reg = registry.get((row.get("source") or "").strip(), {})
            ar = reg.get("attribution_required")
            row["attribution_required"] = "true" if ar is True else ("false" if ar is False else "")
        if not (row.get("attribution_text") or "").strip() and row.get("source") == "doda_audio":
            row["attribution_text"] = "AtlasIA — Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025"
    out_dir = ensure_dir(cfg.path("final_export"))
    csv_path = out_dir / "dataset.csv"
    write_csv(csv_path, keep, METADATA_COLUMNS)

    jsonl_path = out_dir / "dataset.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in keep:
            fh.write(json.dumps({
                "id": row["id"],
                "text": row.get("text_tts") or row.get("text_normalized"),
                "text_original": row.get("text_original"),
                "text_normalized": row.get("text_normalized"),
                "audio": row.get("audio_path"),
                "speaker_id": row.get("speaker_id"),
                "duration": row.get("duration"),
                "sample_rate": row.get("sample_rate"),
                "language": row.get("language"),
                "dialect": row.get("dialect"),
                "split": row.get("split"),
                "source": row.get("source"),
                "data_type": row.get("data_type"),
                "is_synthetic": row.get("is_synthetic"),
                "license": row.get("license"),
                "license_status": row.get("_license_status", "unknown"),
                "attribution_text": (row.get("attribution_text") or
                    ("AtlasIA — Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025"
                     if row.get("source") == "doda_audio" else "")),
            }, ensure_ascii=False) + "\n")

    # manifeste des licences (obligatoire pour redistribuer)
    lic_rows = []
    for row in keep:
        lic_rows.append({
            "id": row["id"],
            "source": row.get("source"),
            "source_url": row.get("source_url"),
            "license": row.get("license"),
            "license_url": row.get("license_url"),
            "license_verified": row.get("license_verified"),
            "license_status": row.get("_license_status", "unknown"),
            "attribution_required": (row.get("attribution_required") or
                ("true" if registry.get((row.get("source") or "").strip(), {}).get("attribution_required") is True else
                 ("false" if registry.get((row.get("source") or "").strip(), {}).get("attribution_required") is False else ""))),
            "attribution_text": (row.get("attribution_text") or
                ("AtlasIA — Moroccan Darija Speech Dataset (DODa-audio-dataset), 2025"
                 if row.get("source") == "doda_audio" else "")),
            "data_type": row.get("data_type"),
            "is_synthetic": row.get("is_synthetic"),
            "split": row.get("split"),
        })
    write_csv(out_dir / "licenses_manifest.csv", lic_rows)

    # répartition synthétique vs humain
    synth = sum(1 for r in keep if r.get("is_synthetic") == "true")
    n_confirmed = sum(1 for r in keep if r.get("_license_status") == "confirmed")
    n_restricted = sum(1 for r in keep if r.get("_license_status") == "restricted")
    n_unknown = sum(1 for r in keep if r.get("_license_status") not in ("confirmed", "restricted"))
    return {
        "n_samples": len(keep),
        "n_synthetic": synth,
        "n_human": len(keep) - synth,
        "n_blocked_by_review": len(review_blocked),
        "n_blocked_by_consent": len(blocked),
        "n_blocked_by_license": 0,
        "n_license_confirmed": n_confirmed,
        "n_license_restricted": n_restricted,
        "n_license_unknown": n_unknown,
        "csv": str(csv_path),
        "jsonl": str(jsonl_path),
    }


# --------------------------------------------------------------------------- #
# Étape 12 : speakers
# --------------------------------------------------------------------------- #
def stage_speakers(cfg: Config) -> Dict[str, Any]:
    """Construit speakers.csv à partir des métadonnées + fiches locuteur."""
    rows = load_metadata(cfg)
    speakers_path = cfg.path("speakers")
    ensure_dir(speakers_path.parent)
    existing = {r.get("speaker_id"): r for r in read_csv(speakers_path)}

    agg: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"n": 0, "duration": 0.0,
                                                         "consent": set(), "genders": set()})
    for row in rows:
        spk = (row.get("speaker_id") or "").strip()
        if not spk:
            continue
        agg[spk]["n"] += 1
        if row.get("consent_status"):
            agg[spk]["consent"].add(row["consent_status"])
        if row.get("gender"):
            agg[spk]["genders"].add(row["gender"])
        try:
            agg[spk]["duration"] += float(row.get("duration") or 0.0)
        except (TypeError, ValueError):
            pass

    out: List[Dict[str, Any]] = []
    for spk, stats in agg.items():
        card = existing.get(spk, {})

        def _pick(field_name: str, fallback_values: Any, default: str = "") -> str:
            """Valeur de la fiche locuteur, sinon valeur déduite des métadonnées."""
            card_value = (card.get(field_name) or "").strip()
            if card_value and card_value.lower() != "unknown":
                return card_value
            if fallback_values:
                return sorted(fallback_values)[0]
            return card_value or default

        row = {c: card.get(c, "") for c in SPEAKER_COLUMNS}
        row.update({
            "speaker_id": spk,
            "num_utterances": stats["n"],
            "total_duration": round(stats["duration"], 2),
            "language": card.get("language") or "ary",
            "consent_status": _pick("consent_status", stats["consent"], "unknown"),
            "gender": _pick("gender", stats["genders"]),
        })
        out.append(row)
    write_csv(speakers_path, out, SPEAKER_COLUMNS)
    return {"n_speakers": len(out), "path": str(speakers_path)}


# --------------------------------------------------------------------------- #
# Étape 13 : application des décisions de revue humaine
# --------------------------------------------------------------------------- #
def stage_apply_review(cfg: Config, decisions_path: Optional[str] = None) -> Dict[str, Any]:
    path = Path(decisions_path) if decisions_path else cfg.path("reports") / "review_decisions.csv"
    decisions = {d.get("id"): d for d in read_csv(path)}
    if not decisions:
        return {"n_decisions": 0, "warning": f"aucun fichier de décisions : {path}"}

    rows = load_metadata(cfg)
    kept: List[Dict[str, Any]] = []
    for row in rows:
        dec = decisions.get(row["id"])
        if dec:
            status = (dec.get("review_status") or "").lower()
            row["review_status"] = status or row.get("review_status")
            if dec.get("review_notes"):
                row["notes"] = (row.get("notes", "") + " | " + dec["review_notes"]).strip(" |")
            if dec.get("corrected_text"):
                row["text_original"] = dec["corrected_text"]
            if status in ("rejected",):
                continue
        kept.append(row)
    save_metadata(cfg, kept)
    return {"n_decisions": len(decisions), "n_kept": len(kept)}
