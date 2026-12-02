"""Transcription automatique (ASR) — module optionnel.

Backends supportés (par ordre de préférence) :
  * ``faster-whisper`` : rapide,installation simple (pip install faster-whisper) ;
  * ``transformers``   : pipeline ASR de Hugging Face (Whisper, w2v2) ;
  * ``none``           : pas de transcription (le pipeline continue, les
    échantillons sans texte restent marqués pour revue humaine).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .utils import LOG

MODEL_LANG = "ar"


@dataclass
class Transcriber:
    backend: str = "none"
    model_name: str = "large-v3"
    device: str = "auto"
    _model: Any = None

    @classmethod
    def create(cls, backend: str = "auto", model_name: str = "large-v3",
               device: str = "auto") -> "Transcriber":
        if backend == "auto":
            backend = "faster-whisper" if _has("faster_whisper") else (
                "transformers" if _has("transformers") else "none")
        t = cls(backend=backend, model_name=model_name, device=device)
        t._load()
        return t

    def _load(self) -> None:
        if self.backend == "faster-whisper":
            try:
                from faster_whisper import WhisperModel

                device = self.device
                if device == "auto":
                    device = "cpu"
                compute = "int8" if device == "cpu" else "float16"
                self._model = WhisperModel(self.model_name, device=device, compute_type=compute)
                LOG.info("faster-whisper chargé : %s (%s)", self.model_name, device)
            except Exception as exc:
                LOG.error("chargement faster-whisper impossible : %s", exc)
                self.backend = "none"
        elif self.backend == "transformers":
            try:
                from transformers import pipeline

                self._model = pipeline("automatic-speech-recognition", model=self.model_name)
                LOG.info("transformers ASR chargé : %s", self.model_name)
            except Exception as exc:
                LOG.error("chargement transformers impossible : %s", exc)
                self.backend = "none"
        else:
            LOG.warning("Aucun backend ASR disponible : la transcription automatique est désactivée.")

    @property
    def available(self) -> bool:
        return self.backend != "none" and self._model is not None

    def transcribe(self, audio_path: str | Path, language: str = MODEL_LANG) -> Dict[str, Any]:
        if not self.available:
            return {"text": "", "status": "unavailable"}
        try:
            if self.backend == "faster-whisper":
                segments, info = self._model.transcribe(
                    str(audio_path), language=language, beam_size=5, vad_filter=True
                )
                text = "".join(seg.text for seg in segments).strip()
                return {"text": text, "status": "ok", "detected_language": info.language,
                        "confidence": getattr(info, "language_probability", None)}
            out = self._model(str(audio_path), generate_kwargs={"language": language})
            return {"text": str(out.get("text", "")).strip(), "status": "ok"}
        except Exception as exc:
            LOG.warning("transcription impossible pour %s : %s", audio_path, exc)
            return {"text": "", "status": "failed", "error": str(exc)}

    def transcribe_many(self, paths: List[str], language: str = MODEL_LANG) -> Dict[str, Dict[str, Any]]:
        return {p: self.transcribe(p, language) for p in paths}


def _has(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False
