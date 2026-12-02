import csv
import json
from collections import Counter

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

meta, cols = [], []
with (ROOT / "outputs/tts_v2/metadata.csv").open(encoding="utf-8-sig", newline="") as f:
    r = csv.DictReader(f)
    cols = list(r.fieldnames or [])
    meta = list(r)

REQUIRED = [
    "sample_id", "audio_path", "source", "source_id", "dataset_split", "text_original",
    "text_tts", "text_hash", "speaker_id", "speaker_group", "tts_ready", "review_status",
    "transcription_status", "audio_status", "validation_status", "consent_status",
    "license", "license_status", "access_conditions", "video_id", "source_audio_path",
    "source_row", "audio_sha256", "text_normalized", "acoustic_status",
]
missing_cols = [c for c in REQUIRED if c not in cols]
missing_values = {}
for r in meta:
    for c in REQUIRED:
        if not (r.get(c) or "").strip():
            missing_values.setdefault(c, []).append(r["sample_id"])
dup_ids = [k for k, v in Counter(r["sample_id"] for r in meta).items() if v > 1]
dup_paths = [k for k, v in Counter(r["audio_path"] for r in meta).items() if v > 1]
dup_groups = [k for k, v in Counter(r["speaker_group"] for r in meta).items() if v > 1]
bad_durations = [r["sample_id"] for r in meta if not (0.55 <= float(r["duration_seconds"]) <= 15.05)]
bad_splits = [r["sample_id"] for r in meta if r["dataset_split"] and r["dataset_split"] not in ("train", "validation", "test")]
bad_speakers = [r["speaker_id"] for r in meta if r["speaker_id"] not in (
    "doda_f1", "doda_f2", "doda_f3", "doda_f4", "doda_m1", "doda_m2", "doda_m3", "unknown")]
bad_sources = [r["source"] for r in meta if r["source"] not in (
    "doda_audio", "dvoice_darija", "anassdabaghi_tts_darija", "kandir_darija_tts_clean")]
bad_tts_ready = [r["sample_id"] for r in meta if r["tts_ready"] not in ("true", "false")]
review_status = dict(Counter(r["review_status"] for r in meta))
transcription_status = dict(Counter(r["transcription_status"] for r in meta))
audio_status = dict(Counter(r["audio_status"] for r in meta))
validation_status = dict(Counter(r["validation_status"] for r in meta))
consent_status = dict(Counter(r["consent_status"] for r in meta))

result = {
    "metadata_columns_total": len(cols),
    "required_missing_columns": missing_cols,
    "required_missing_values": {k: len(v) for k, v in missing_values.items()},
    "missing_value_samples": {k: v[:3] for k, v in missing_values.items()},
    "duplicate_sample_ids": dup_ids,
    "duplicate_audio_paths": dup_paths,
    "rows": len(meta),
    "bad_durations": len(bad_durations),
    "bad_splits": len(bad_splits),
    "bad_speaker_ids": len(bad_speakers),
    "bad_sources": len(bad_sources),
    "bad_tts_ready": len(bad_tts_ready),
    "review_status": review_status,
    "transcription_status": transcription_status,
    "audio_status": audio_status,
    "validation_status": validation_status,
    "consent_status": consent_status,
}
(ROOT / "reports/final_cleanup_audit_verification.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
