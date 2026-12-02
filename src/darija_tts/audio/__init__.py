"""Sous-paquet audio : I/O, normalisation, contrôle qualité."""
from .io import (  # noqa: F401
    AudioError,
    AudioInfo,
    convert_with_ffmpeg,
    frame_rms,
    load_audio,
    normalize_rms,
    peak_dbfs,
    probe,
    resample,
    rms_dbfs,
    standardize,
    to_mono,
    trim_silence,
    write_wav,
)
from .quality import AudioQuality, QualityCheck, analyze_array, analyze_file  # noqa: F401
