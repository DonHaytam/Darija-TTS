"""Model A (VITS trained from scratch, Coqui TTS): runs in the coqui env, called by tts_test_gui.py.

usage: model_a_synthesize.py <model_dir> <text> <out.wav>
"""
import json
import sys
from pathlib import Path

import soundfile as sf
import torch
from TTS.tts.configs.vits_config import VitsConfig
from TTS.tts.models.vits import Vits

SPEAKER = "anass_KdVL3URhLqw"  # speaker of the model's own test sentences


def main():
    d, text, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    raw = json.loads((d / "config.json").read_text(encoding="utf-8"))
    raw["model_args"]["num_speakers"] = len(raw["speakers"])  # checkpoint has speaker layers the config does not declare
    cfg = VitsConfig()
    cfg.from_dict(raw)
    model = Vits.init_from_config(cfg)
    model.load_checkpoint(cfg, str(d / "checkpoint_6000.pth"), eval=True)
    ids = model.tokenizer.text_to_ids(text)
    if not ids:  # the model's vocabulary is Arabic: Latin-only text leaves nothing to say
        sys.exit("none of the characters is in the model vocabulary (use Arabic script)")
    with torch.no_grad():
        res = model.inference(torch.LongTensor(ids).unsqueeze(0),
                              {"x_lengths": torch.tensor([len(ids)]),
                               "speaker_ids": torch.tensor([raw["speakers"].index(SPEAKER)])})
    sf.write(out, res["model_outputs"][0, 0].numpy(), cfg.audio.sample_rate)


if __name__ == "__main__":
    main()
