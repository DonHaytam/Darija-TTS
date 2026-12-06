"""Audit: can original speaker IDs be recovered for the scratch sources? Writes the mapping and stats to scratch_tier_v3.

Speaker identity is taken only from original metadata. None of the four sources has a speaker field, so every
recording is `unassigned`. Recording groups (video id, session code, source file) are kept as evidence, not as speakers.
Original rows are re-read in the same order prepare.py used (id n = n-th row), and each mapping is checked by text.
Read-only on raw data, scratch_tier and scratch_tier_v2. Usage: python scripts/audit_speaker_ids.py
"""
import csv
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

import prepare as P

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "scratch_tier_v3"
GROUP_PATTERNS = {  # the only original filename structures that carry a grouping token
    "anass_tts_darija": re.compile(r"^(.+)_\d+\.wav$"),          # <youtube_id>_<cue>.wav
    "darija_stt_mix": re.compile(r"^(S\d+)-C\d+-R\d+_"),        # S<n>-C03-R<n>: S and R always equal
    "snousnou_darija_asr": re.compile(r"^(audio\d+)_chunk_\d+\.wav$"),  # audio<n>_chunk_<k>.wav
}


def original_rows(sid, raw_dir):
    """(audio_name, transcription) for each original row, in prepare.py order (sorted files, file order)."""
    if sid == "fahd_darija_tts":
        rows = []
        for name in ["metadata_train.csv", "metadata_val.csv"]:
            with open(raw_dir / name, encoding="utf-8", newline="") as f:
                rows += [(r["file_name"], r["transcription"]) for r in csv.DictReader(f)]
        return rows
    field = "file" if sid == "snousnou_darija_asr" else "audio"
    text = "text" if sid == "snousnou_darija_asr" else "transcription"
    rows = []
    for p in sorted(raw_dir.rglob("*.parquet")):
        t = pq.read_table(p, columns=[f"{field}.path", text])  # nested leaf; pyarrow names it 'path'
        rows += list(zip(t.column(0).to_pylist(), t.column(1).to_pylist()))
    return rows


def group_of(sid, name):
    m = GROUP_PATTERNS.get(sid)
    hit = m.match(name) if m and name else None
    return hit.group(1) if hit else ""


def main():
    cfg = json.loads((ROOT / "configs" / "scratch.json").read_text(encoding="utf-8"))
    manifest = list(csv.DictReader(open(ROOT / "data/scratch_tier_v2/manifests/darija/manifest.csv", encoding="utf-8", newline="")))
    by_source = {}
    for r in manifest:
        by_source.setdefault(r["source"], []).append(r)

    mapping, stats = [], {}
    for sid in cfg["sources"]:
        orig = original_rows(sid, ROOT / "data/raw" / sid)
        rows = by_source.get(sid, [])
        # Row n of the manifest for this source must be original row n (prepare numbers from 1 per source/side).
        assert len(orig) == len(rows), f"{sid}: {len(orig)} original rows vs {len(rows)} manifest rows"
        mismatch = 0
        groups = Counter()
        for n, (r, (name, text)) in enumerate(zip(rows, orig), 1):
            assert r["id"] == f"{sid}-darija-{n:06d}", f"id order broken at {r['id']}"
            ok = P.clean_text(text) == r["text"]
            mismatch += not ok
            g = group_of(sid, name)
            groups[g or "(none)"] += 1
            evidence = (f"no speaker field in original metadata; original name {name!r}; "
                        f"text_match={ok}; recording_group={g or 'none'} (not a speaker)")
            mapping.append({"recording_id": r["id"], "source": sid, "original_speaker_id": "",
                            "global_speaker_id": "", "mapping_status": "unassigned",
                            "mapping_evidence": evidence, "recording_group": g, "original_name": name,
                            "text_match": ok, "quality_status": r["quality_status"]})
        stats[sid] = {"recordings": len(rows), "text_verified": len(rows) - mismatch,
                      "recovered_speaker_ids": 0, "unassigned": len(rows), "unique_original_speakers": 0,
                      "recording_groups": len([k for k in groups if k != "(none)"]),
                      "recordings_per_group": dict(groups.most_common(50))}
    with open(OUT / "speaker_mapping.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mapping[0].keys()))
        w.writeheader()
        w.writerows(mapping)
    (OUT / "speaker_recovery_stats.json").write_text(
        json.dumps({"sources": stats, "total_recordings": len(mapping),
                    "total_recovered_speaker_ids": 0,
                    "reason": "no source provides a speaker field; audio filenames give recording groups only"},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("recordings", "text_verified")} for k, v in stats.items()}, indent=2))


if __name__ == "__main__":
    main()
