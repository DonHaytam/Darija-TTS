"""Tests for the speaker-ID audit: recording-group extraction from original filenames."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import audit_speaker_ids as A  # noqa: E402


def test_group_extraction_per_source():
    assert A.group_of("anass_tts_darija", "4GVIWKj_ZjI_0002.wav") == "4GVIWKj_ZjI"  # YouTube id may contain '_'
    assert A.group_of("anass_tts_darija", "thWHIn2-zMk_0010.wav") == "thWHIn2-zMk"
    assert A.group_of("darija_stt_mix", "S30-C03-R30_034252-034353.wav") == "S30"
    assert A.group_of("darija_stt_mix", "BHoFn3rHPx8_137.783.wav") == ""  # no session code: no group
    assert A.group_of("snousnou_darija_asr", "audio6_chunk_0.wav") == "audio6"
    assert A.group_of("fahd_darija_tts", "wavs_16k/002045.wav") == ""  # numeric names carry no group
    assert A.group_of("anass_tts_darija", None) == ""
