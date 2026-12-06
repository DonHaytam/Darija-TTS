"""Unit tests for scripts/split_scratch.py on synthetic manifest rows."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import split_scratch as S  # noqa: E402


def row(i, status="pass"):
    return {"id": f"x-{i:06d}", "speaker_id": "", "quality_status": status, "split": "", "duration_s": "1.0"}


def test_flagged_and_rejected_rows_are_never_split():
    rows = [row(i) for i in range(50)] + [row(100, "flagged"), row(101, "rejected")]
    S.assign(rows)
    assert rows[-2]["split"] == "" and rows[-1]["split"] == ""


def test_split_is_deterministic_and_covers_all_splits():
    rows = [row(i) for i in range(5000)]
    S.assign(rows)
    first = [r["split"] for r in rows]
    S.assign(rows)
    assert first == [r["split"] for r in rows]
    counts = S.check(rows)
    assert abs(counts["train"] / 5000 - 0.8) < 0.03
