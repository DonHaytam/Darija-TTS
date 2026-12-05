"""Checkpoint safety: atomic save, no overwrite, fallback past a corrupt file, resume from the next epoch."""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "colab"))
import checkpointing as C  # noqa: E402


def _state(epoch, model, opt):
    return {"epoch": epoch, "global_step": epoch * 10, "model": model.state_dict(), "optimizer": opt.state_dict()}


def test_save_resume_and_fallback(tmp_path):
    m = torch.nn.Linear(3, 3)
    opt = torch.optim.AdamW(m.parameters())
    for e in (1, 2, 3):
        m.weight.data.fill_(float(e))
        C.save_epoch(tmp_path, _state(e, m, opt))
    assert not list(tmp_path.glob("*.tmp")), "no temporary file may remain"
    assert (tmp_path / "latest_checkpoint.json").exists()
    got = C.load_latest(tmp_path)
    assert got["epoch"] == 3 and got["global_step"] == 30
    assert torch.allclose(got["model"]["weight"], torch.full((3, 3), 3.0))

    try:
        C.save_epoch(tmp_path, _state(3, m, opt))
        raise AssertionError("completed checkpoint was overwritten")
    except FileExistsError:
        pass

    (tmp_path / "latest_checkpoint.pt").write_bytes(b"truncated")  # simulate Drive cut mid-copy
    (tmp_path / "checkpoint_epoch_003.pt").write_bytes(b"truncated")
    assert C.load_latest(tmp_path)["epoch"] == 2, "must fall back to the last valid epoch"
    assert (tmp_path / "checkpoint_epoch_001.pt").exists(), "older checkpoints are never deleted"


def test_empty_folder_returns_none(tmp_path):
    assert C.load_latest(tmp_path / "missing") is None
