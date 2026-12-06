"""Build data/final_darija_tts_v4 from data/scratch_tier_v2 (the 4 scratch sources).

Changes against v2: text normalisation (NFKC, tatweel removed), empty or non-lexical transcripts dropped, and a split
by normalised text so no transcript appears in two splits. Speaker IDs stay empty (none recoverable). Audio is
referenced in place under data/scratch_tier_v2 and not copied (disk). Flagged rows are kept but not used for training.
Usage: python scripts/build_final_v4.py
"""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import prepare as P

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "scratch_tier_v2"
OUT = ROOT / "data" / "final_darija_tts_v4"
AUDIO_PREFIX = "data/scratch_tier_v2"  # audio_path is relative to the project root
TATWEEL = "ـ"  # elongation mark, no sound
FIELDS = ["recording_id", "audio_path", "text", "model_text", "mms_ok", "text_original", "duration_s", "source",
          "speaker_id", "speaker_status", "quality_status", "quality_notes", "audio_sha256", "split"]


def normalize(text):
    # zero-width space, word joiner, BOM: invisible, not removed by prepare.clean_text; ZWJ/ZWNJ are kept on purpose
    t = unicodedata.normalize("NFKC", P.clean_text(text)).replace(TATWEEL, "")
    t = re.sub("[​⁠﻿]", "", t)
    return re.sub(r"\s+", " ", t).strip()


_VOCAB_FILE = ROOT / "models" / "mms-tts-ara" / "vocab.json"
# shortcut: None when models/ is absent; model_text_ok() then refuses to run, so the module imports without model files
MODEL_VOCAB = set(json.loads(_VOCAB_FILE.read_text(encoding="utf-8"))) if _VOCAB_FILE.exists() else None
DIACRITICS = re.compile("[ً-ْٰ]")  # harakat: not in the MMS vocabulary
TURN_MARK = re.compile(r">+")  # subtitle speaker-turn markers, not speech; NOT used as speaker evidence


def model_text(text):
    """Target text for the Arabic MMS-TTS vocabulary: no turn markers, diacritics or punctuation."""
    t = TURN_MARK.sub(" ", text)
    t = DIACRITICS.sub("", t)
    t = "".join(c for c in t if not unicodedata.category(c).startswith("P"))
    return re.sub(r"\s+", " ", t).strip()


def mms_ok(text):
    if MODEL_VOCAB is None:
        raise RuntimeError("models/mms-tts-ara/vocab.json missing: cannot compute mms_ok")
    return bool(text) and all(c in MODEL_VOCAB or c == " " for c in text)


def text_split(text):
    """Split by model-level text, so a sentence and its diacritic/punctuation variants never cross splits. 80/10/10."""
    u = int(hashlib.sha256(f"13:{text}".encode()).hexdigest()[:12], 16) / 2 ** 48
    return "train" if u < 0.8 else "validation" if u < 0.9 else "test"


def build(rows):
    kept, excluded = [], []
    for r in rows:
        base = {"recording_id": r["id"], "audio_path": f"{AUDIO_PREFIX}/{r['audio_path']}" if r["audio_path"] else "",
                "text_original": r["text"], "duration_s": r["duration_s"], "source": r["source"],
                "speaker_id": "", "speaker_status": "unknown", "quality_status": r["quality_status"],
                "quality_notes": r["quality_notes"], "audio_sha256": r["audio_sha256"]}
        if r["quality_status"] == "rejected":
            excluded.append(base | {"text": "", "split": "", "quality_notes": "rejected:" + r["quality_notes"]})
            continue
        text = normalize(r["text"])
        rej, _ = P.check_text(text)
        mt = model_text(text)
        if rej or not mt:
            excluded.append(base | {"text": text, "split": "", "quality_notes": ";".join(rej) or "empty_after_model_text"})
            continue
        split = "review" if r["quality_status"] == "flagged" else text_split(mt)
        kept.append(base | {"text": text, "model_text": mt, "mms_ok": mms_ok(mt), "split": split})
    return kept, excluded


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    rows = list(csv.DictReader(open(SRC / "manifests/darija/manifest.csv", encoding="utf-8", newline="")))
    kept, excluded = build(rows)
    meta = OUT / "metadata"
    meta.mkdir(parents=True)

    def write(path, data):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(data)

    write(meta / "metadata.csv", kept)
    for sp in ("train", "validation", "test", "review"):
        write(meta / f"{sp}.csv", [k for k in kept if k["split"] == sp])
    write(meta / "excluded.csv", excluded)

    # Self-checks: no transcript and no audio file in two splits; no excluded row in a split.
    split_of = {}
    for k in kept:
        if k["split"] in ("train", "validation", "test"):
            assert split_of.setdefault(k["model_text"], k["split"]) == k["split"], "transcript leaks across splits"
    audio_split = Counter(k["audio_sha256"] for k in kept if k["split"] in ("train", "validation", "test"))
    assert max(audio_split.values()) == 1, "same audio in two rows of training splits"
    hours = lambda rs: round(sum(float(k["duration_s"]) for k in rs) / 3600, 3)
    stats = {
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_rows": len(rows), "kept": len(kept), "excluded": len(excluded),
        "excluded_reasons": dict(Counter(e["quality_notes"] for e in excluded)),
        "text_changed_by_normalisation": sum(k["text"] != k["text_original"] for k in kept),
        "mms_ok_rows": {sp: sum(k["mms_ok"] and k["split"] == sp for k in kept) for sp in ("train", "validation", "test")},
        "mms_ok_hours": {sp: hours([k for k in kept if k["mms_ok"] and k["split"] == sp]) for sp in ("train", "validation", "test")},
        "by_split": {sp: {"rows": sum(k["split"] == sp for k in kept),
                          "hours": hours([k for k in kept if k["split"] == sp])}
                     for sp in ("train", "validation", "test", "review")},
        "by_source": dict(Counter(k["source"] for k in kept)),
        "speakers_known": 0, "speakers_unknown": len(kept),
        "transcript_overlap_across_splits": 0,
        "split_rule": "sha256(seed 13 + model_text), 80/10/10; flagged rows not in any training split",
        "model_text_rule": "drop '>' turn markers, harakat and punctuation; mms_ok = every char in models/mms-tts-ara vocab",
        "audio_location": AUDIO_PREFIX + " (referenced in place, not copied)",
        "licence_status": "not verified (user instruction: technical experiments only)",
    }
    (OUT / "quality_report.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("input_rows", "kept", "excluded", "by_split")}, indent=2))


if __name__ == "__main__":
    main()
