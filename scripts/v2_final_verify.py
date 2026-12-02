import csv
import hashlib
import json
from pathlib import Path

from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])


v1_ck = json.loads((ROOT / "outputs/tts_final/checksums.json").read_text(encoding="utf-8"))
v1_bad = [
    rel for rel, exp in v1_ck.items()
    if not (ROOT / rel).is_file() or sha256_file(ROOT / rel) != exp
]
v2_ck = json.loads((ROOT / "outputs/tts_v2/checksums.json").read_text(encoding="utf-8"))
v2_bad = [
    rel for rel, exp in v2_ck.items()
    if not (ROOT / rel).is_file() or sha256_file(ROOT / rel) != exp
]

meta, cols = read_csv(ROOT / "outputs/tts_v2/metadata.csv")
v1_meta, _ = read_csv(ROOT / "outputs/tts_final/metadata.csv")

sources = {}
for r in meta:
    sources[r["source"]] = sources.get(r["source"], 0) + 1
hours = sum(float(r["duration_seconds"]) for r in meta) / 3600
audio_missing = [r["sample_id"] for r in meta if not (ROOT / r["audio_path"]).is_file()]

from collections import Counter
spk_ids = sorted({r["speaker_id"] for r in meta})
groups = {r["speaker_group"] for r in meta}
acoustic_status = dict(Counter(r["acoustic_status"] for r in meta))
confidence = dict(Counter(r["speaker_metadata_confidence"] for r in meta))

result = {
    "verification_timestamp": datetime.now().isoformat(timespec="seconds"),
    "v1": {
        "checksums_total": len(v1_ck),
        "checksums_bad": v1_bad,
        "rows": len(v1_meta),
        "columns": len(v1_meta[0]),
    },
    "v2": {
        "checksums_total": len(v2_ck),
        "checksums_bad": v2_bad,
        "rows": len(meta),
        "columns": len(cols),
        "sources": sources,
        "duration_hours": round(hours, 4),
        "audio_missing": len(audio_missing),
        "acoustic_status": acoustic_status,
        "speaker_metadata_confidence": confidence,
        "unique_speaker_ids": len(spk_ids),
        "unique_groups": len(groups),
    },
}
(ROOT / "reports/final_cleanup_audit_verification.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
