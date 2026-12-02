# TTS Training Roadmap (future work — no training in this repo)

## Candidate architectures
- VITS: end-to-end, good for single/multi-speaker, needs ~5–10 h minimum.
- YourTTS: multi-speaker, speaker conditioning, zero-shot capable.
- XTTS: multilingual, strong speaker adaptation, heavier GPU.
- Coqui TTS compatible approaches.

## Realistic starting point
VITS or YourTTS for multi-speaker, given ~3.2 h current corpus; fine-tune after reaching 10 h.

## Preparation checklist
- Text normalization (done: text_tts).
- Audio preprocessing (16 kHz mono WAV).
- Speaker IDs.
- Train/valid/test integrity.
- Vocabulary coverage.
- Model config & evaluation.

## Evaluation metrics
MOS, speaker similarity, WER, intelligibility, pronunciation accuracy, naturalness, prosody.

No model training is executed as part of this dataset project.