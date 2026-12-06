"""Atomic per-epoch checkpoints on a persistent folder (Google Drive in Colab). Never deletes a completed checkpoint.

A checkpoint is a dict with at least 'epoch' (completed epochs, 1-based) and 'global_step'.
Save: write to *.tmp, reload to verify, rename. latest_checkpoint.pt is a verified copy of the newest epoch file.
Load: try latest_checkpoint.pt, then epoch files newest first, skipping any that fail to load.
"""
import json
import os
import shutil
from pathlib import Path

import torch

LATEST_PT, LATEST_JSON = "latest_checkpoint.pt", "latest_checkpoint.json"


def save_epoch(ckpt_dir, state):
    d = Path(ckpt_dir)
    d.mkdir(parents=True, exist_ok=True)
    final = d / f"checkpoint_epoch_{state['epoch']:03d}.pt"
    if final.exists():
        raise FileExistsError(f"{final} already exists; completed checkpoints are never overwritten")
    tmp = final.with_name(final.name + ".tmp")
    torch.save(state, tmp)
    if torch.load(tmp, map_location="cpu", weights_only=False).get("epoch") != state["epoch"]:
        tmp.unlink()
        raise RuntimeError(f"verification failed for {final.name}; nothing was published")
    os.replace(tmp, final)
    latest_tmp = d / (LATEST_PT + ".tmp")
    shutil.copyfile(final, latest_tmp)
    os.replace(latest_tmp, d / LATEST_PT)
    meta = {"epoch": state["epoch"], "global_step": state["global_step"], "file": final.name,
            "bytes": final.stat().st_size}
    json_tmp = d / (LATEST_JSON + ".tmp")
    json_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(json_tmp, d / LATEST_JSON)
    return final


def load_latest(ckpt_dir):
    """Newest checkpoint that loads, or None. Unreadable files are reported and skipped, never deleted."""
    d = Path(ckpt_dir)
    if not d.exists():
        return None
    for p in [d / LATEST_PT] + sorted(d.glob("checkpoint_epoch_*.pt"), reverse=True):
        if not p.exists():
            continue
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:  # a half-written file from a crashed session
            print(f"skipping unreadable checkpoint {p.name}: {e}")
    return None
