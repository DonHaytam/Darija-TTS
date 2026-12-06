"""Patch ylacombe/finetune-hf-vits run_vits_finetuning.py for per-epoch Drive checkpoints and resume.

Usage: python patch_upstream.py path/to/run_vits_finetuning.py
Each edit must match exactly once, otherwise nothing is written (the upstream file changed).
Run training with --save_steps 1000000000 so the upstream step checkpoints (which delete old ones) never fire.
Env: DARIJA_CKPT_DIR = Drive folder for checkpoints. Pass --resume_from_checkpoint <same folder> to resume.
"""
import sys
from pathlib import Path

RESUME_START = "    # Potentially load in the weights and states from a previous save\n"
RESUME_END = "    progress_bar = tqdm("
NEW_RESUME = '''    # Drive-backed resume (colab/checkpointing.py). Refuses to start fresh over an existing checkpoint.
    ckpt_dir = os.environ["DARIJA_CKPT_DIR"]
    existing = load_latest(ckpt_dir)
    if training_args.resume_from_checkpoint:
        if existing is None:
            accelerator.print("No valid checkpoint in Drive; starting a new run.")
            initial_global_step = 0
        else:
            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.load_state_dict(existing["generator"])
            accelerator.unwrap_model(discriminator).load_state_dict(existing["discriminator"])
            gen_optimizer.load_state_dict(existing["gen_optimizer"])
            disc_optimizer.load_state_dict(existing["disc_optimizer"])
            gen_lr_scheduler.load_state_dict(existing["gen_lr_scheduler"])
            disc_lr_scheduler.load_state_dict(existing["disc_lr_scheduler"])
            torch.set_rng_state(existing["rng"]["torch"])
            if existing["rng"]["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(existing["rng"]["cuda"])
            global_step = existing["global_step"]
            first_epoch = existing["epoch"]  # epochs completed; the next one is first_epoch (0-based)
            initial_global_step = global_step
            accelerator.print(f"Resumed after completed epoch {first_epoch} (global step {global_step}).")
    elif existing is not None:
        raise RuntimeError(f"A valid checkpoint exists in {ckpt_dir}. Pass --resume_from_checkpoint to continue it.")
    else:
        initial_global_step = 0

'''
EPOCH_ANCHOR = "\n    accelerator.wait_for_everyone()\n    if accelerator.is_main_process:\n        epoch = training_args.num_train_epochs"
EPOCH_SAVE = '''
        # Completed epoch -> Drive, verified, atomic. Runs on the main process only.
        if accelerator.is_main_process:
            save_epoch(ckpt_dir, {
                "epoch": epoch + 1,
                "global_step": global_step,
                "generator": accelerator.unwrap_model(model).state_dict(),
                "discriminator": accelerator.unwrap_model(discriminator).state_dict(),
                "gen_optimizer": gen_optimizer.state_dict(),
                "disc_optimizer": disc_optimizer.state_dict(),
                "gen_lr_scheduler": gen_lr_scheduler.state_dict(),
                "disc_lr_scheduler": disc_lr_scheduler.state_dict(),
                "rng": {"torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                "config": training_args.to_dict(),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            })
        accelerator.wait_for_everyone()
'''
IMPORT_ANCHOR = "\nfrom utils import "


def patch(src):
    a, b = src.count(RESUME_START), src.count(RESUME_END)
    assert a == 1 and b == 1, f"resume block anchors found {a}/{b}"
    s, e = src.index(RESUME_START), src.index(RESUME_END)
    src = src[:s] + NEW_RESUME + src[e:]
    assert src.count(EPOCH_ANCHOR) == 1, "epoch-end anchor not unique"
    src = src.replace(EPOCH_ANCHOR, EPOCH_SAVE + EPOCH_ANCHOR)
    assert src.count(IMPORT_ANCHOR) == 1, "import anchor not unique"
    return src.replace(IMPORT_ANCHOR, "\nfrom checkpointing import load_latest, save_epoch" + IMPORT_ANCHOR)


if __name__ == "__main__":
    p = Path(sys.argv[1])
    p.write_text(patch(p.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"patched {p}")
