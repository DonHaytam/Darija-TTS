"""GUI backend: unsupported characters are reported, and a real synthesis returns a decodable WAV."""
import base64
import io
import sys
from pathlib import Path

import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import tts_test_gui as G  # noqa: E402

# Stand-in for models/mms-tts-ara/vocab.json (untracked): Arabic letters and space only
ARABIC_VOCAB = set("ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءئؤإأآة ")


@pytest.fixture(autouse=True)
def _stand_in_vocab(monkeypatch):
    monkeypatch.setattr(G, "VOCAB", ARABIC_VOCAB)


def test_unsupported_chars_lists_latin_and_punctuation_only():
    assert G.unsupported_chars("مرحبا بيكم") == []
    assert G.unsupported_chars("hello مرحبا!") == ["!", "e", "h", "l", "o"]


def test_synthesize_rejects_text_without_vocabulary_characters():
    import pytest
    for bad in ["a", "1", "ـ"]:
        with pytest.raises(ValueError):
            G.synthesize(bad)


def test_uninstalled_model_is_refused_not_loaded(monkeypatch):
    import pytest
    monkeypatch.setitem(G.MODELS["darija-500m"], "dir", None)
    with pytest.raises(ValueError, match="not installed"):
        G.synthesize("مرحبا", "darija-500m")


def test_speecht5_normalizer_matches_the_model_probes():
    # probes from models/speecht5-darija/normalisation.json, except the number-to-words case
    assert G.speecht5_normalize("Café ÉTÉ zwiiiine!!") == "cafe ete zwiine!"
    assert G.speecht5_normalize("sh ch kh gh") == "ch ch kh gh"
    assert G.speecht5_normalize("5oya 9ra 7na 8ir 6ab 2ana") == "khoya qra hhna ghir ttab aana"
    assert G.speecht5_normalize("salam, kifach nta? labas 3lik?") == "salam, kifach nta? labas aalik?"


def test_speecht5_refuses_arabic_script():
    import pytest
    with pytest.raises(ValueError, match="Latin-script"):
        G.synthesize("مرحبا", "speecht5-voix2")


def test_habibi_without_its_environment_is_refused(monkeypatch):
    import pytest
    monkeypatch.setattr(G, "HABIBI_CLI", G.ROOT / "missing" / "habibi-tts_infer-cli.exe")
    with pytest.raises(ValueError, match="Habibi needs"):
        G.synthesize("مرحبا", "habibi-mar")


def test_model_a_without_coqui_env_is_refused(monkeypatch):
    import pytest
    monkeypatch.setattr(G, "COQUI_PY", G.ROOT / "missing" / "python.exe")
    with pytest.raises(ValueError, match="Model A needs"):
        G.synthesize("مرحبا", "model-a")


@pytest.mark.skipif(not (G.MODEL_DIR / "vocab.json").exists(), reason="real MMS model not installed in models/")
def test_synthesize_returns_valid_wav():
    out = G.synthesize("مرحبا بيكم")
    audio, sr = sf.read(io.BytesIO(base64.b64decode(out["wav"])))
    assert sr == 16000 and len(audio) > 0 and out["audio_s"] > 0
    assert out["rtf"] > 0 and out["dropped"] == []
