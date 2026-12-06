"""Tests for the speaker-discovery scripts. Synthetic audio and synthetic embeddings only; no pretrained model is loaded."""
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import cluster_speakers as C  # noqa: E402
import extract_speaker_embeddings as E  # noqa: E402
import split_scratch_speaker as S  # noqa: E402

CFG = E.load_config()


def write_wav(path, sr=16000, ch=1, sub="PCM_16", secs=2.0, data=None):
    if data is None:
        data = (0.3 * np.sin(2 * np.pi * 150 * np.arange(int(sr * secs)) / sr)).astype(np.float32)
    if ch > 1:
        data = np.stack([data] * ch, axis=1)
    sf.write(path, data, sr, subtype=sub)
    return path


def test_check_wav_accepts_valid_and_rejects_bad_files(tmp_path):
    a = CFG["audio"]
    assert E.check_wav(write_wav(tmp_path / "ok.wav"), a)[0] is None
    assert E.check_wav(write_wav(tmp_path / "st.wav", ch=2), a)[0] == "not_mono"
    assert E.check_wav(write_wav(tmp_path / "sr.wav", sr=44100), a)[0] == "wrong_sample_rate"
    assert E.check_wav(write_wav(tmp_path / "fl.wav", sub="FLOAT"), a)[0] == "not_pcm16"
    assert E.check_wav(write_wav(tmp_path / "sh.wav", secs=0.5), a)[0] == "too_short"
    assert E.check_wav(tmp_path / "missing.wav", a)[0] == "unreadable"


def test_load_wav_removes_dc_and_rejects_non_finite(tmp_path):
    x = E.load_wav(write_wav(tmp_path / "dc.wav", data=np.full(16000, 0.2, np.float32) + 0.1 * np.sin(np.arange(16000))))
    assert abs(float(x.mean())) < 1e-4
    bad = np.full(16000, np.nan, np.float32)
    with pytest.raises(ValueError):  # float subtype keeps the NaN; PCM16 would turn it into 0
        E.load_wav(write_wav(tmp_path / "nan.wav", sub="FLOAT", data=bad))


def test_l2_normalize_gives_unit_norm_and_is_zero_safe():
    X = E.l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(X[0]), 1.0)
    assert np.isfinite(X).all()


def test_extract_isolates_bad_recordings_and_keeps_metadata(tmp_path):
    def fake_encode(waves):
        if any(len(w) == 7 for w in waves):
            raise RuntimeError("boom")
        return np.stack([np.full(4, len(w), np.float32) for w in waves])

    good = write_wav(tmp_path / "g.wav")
    bad = write_wav(tmp_path / "b.wav", data=np.zeros(7, np.float32))

    def entry(i, path, reason=None):
        return {"rec_id": f"r{i}", "manifest_row": i, "audio_path": path.name, "source": "src_a",
                "path": path, "reason": reason, "duration_s": "1.0"}  # set by check_wav in real runs

    entries = [entry(0, good), entry(1, bad), entry(2, good, "too_short"), entry(3, tmp_path / "gone.wav"), entry(4, good)]
    index, vecs = E.extract(entries, fake_encode, batch_size=8)
    by_id = {e["rec_id"]: e for e in index}  # order differs: rejections are logged at once, batches at flush
    assert [by_id[f"r{i}"]["status"] for i in range(5)] == ["ok", "failed", "rejected", "failed", "ok"]
    assert by_id["r1"]["reason"] == "encode_error:RuntimeError"
    assert by_id["r3"]["reason"].startswith("load_error")
    assert sorted(e["emb_row"] for e in index if e["status"] == "ok") == [0, 1]
    assert vecs.shape == (2, 4)
    assert all(e["source"] == "src_a" for e in index)


def test_cosine_similarity_of_recording_with_itself_is_one():
    X = E.l2_normalize(np.random.default_rng(0).standard_normal((20, 16)))
    assert np.allclose(np.diag(X @ X.T), 1.0)


def _clustered(seed=0, per=40, k=3, noise=10, dim=192):
    rng = np.random.default_rng(seed)
    centers = E.l2_normalize(rng.standard_normal((k, dim)))
    parts = [c + 0.05 * rng.standard_normal((per, dim)) for c in centers]
    parts.append(rng.standard_normal((noise, dim)))
    return E.l2_normalize(np.vstack(parts)), per, k, noise


def test_agglomerative_recovers_clusters_and_leaves_noise_unassigned():
    X, per, k, noise = _clustered()
    labels, _ = C.agglomerative(X, 0.5, CFG["clustering"], np.random.default_rng(0))
    assert len(set(labels[labels >= 0])) == k
    assert (labels[-noise:] == -1).all()
    for c in range(k):
        block = labels[c * per:(c + 1) * per]
        assert len(set(block)) == 1 and block[0] >= 0


def test_pseudo_ids_are_stable_and_ordered_by_size():
    assert C.pseudo_ids(np.array([2, 2, 2, 0, 0, -1])) == [
        "pseudo_speaker_001"] * 3 + ["pseudo_speaker_002"] * 2 + [""]
    assert C.pseudo_ids(np.array([7, 7, 7, 1, 1, -1])) == C.pseudo_ids(np.array([2, 2, 2, 0, 0, -1]))


def test_select_rule_rejects_when_no_candidate_is_cohesive():
    cands = [{"name": "a", "n_clusters": 5, "assigned": 900, "median_within_similarity": 0.3},
             {"name": "b", "n_clusters": 1, "assigned": 999, "median_within_similarity": 0.95}]
    assert C.select(cands, 0.6) is None
    cands[0]["median_within_similarity"] = 0.7
    assert C.select(cands, 0.6) == "a"


def _rows(n=100, speakers=7):
    return [{"id": f"x{i}", "duration_s": "1.0", "source": "src_a",
             "pseudo_speaker_id": f"pseudo_speaker_{i % speakers + 1:03d}" if i < 70 else ""} for i in range(n)]


def test_speaker_split_keeps_each_speaker_in_one_split_and_unassigned_out():
    rows = _rows()
    S.speaker_split(rows, CFG["split"]["ratios"], CFG["split"]["seed"])
    seen = {}
    for r in rows:
        if r["pseudo_speaker_id"]:
            assert seen.setdefault(r["pseudo_speaker_id"], r["split_speaker"]) == r["split_speaker"]
            assert r["split_speaker"] in ("train", "validation", "test")
        else:
            assert r["split_speaker"] == "unassigned"


def test_speaker_split_preserves_metadata():
    rows = _rows()
    S.speaker_split(rows, CFG["split"]["ratios"], CFG["split"]["seed"])
    assert all(r["source"] == "src_a" and r["id"] == f"x{i}" for i, r in enumerate(rows))


def test_hash_fallback_is_recording_level_and_deterministic():
    a = _rows()
    b = _rows()
    S.hash_split(a)
    S.hash_split(b)
    assert [r["split_hash"] for r in a] == [r["split_hash"] for r in b]
    assert set(r["split_hash"] for r in a) <= {"train", "validation", "test"}


def test_speaker_split_usable_only_when_every_split_has_hours():
    ok = {"train": {"hours": 8}, "validation": {"hours": 1}, "test": {"hours": 1}}
    assert S.speaker_split_is_usable(ok, 0.05)[0]
    empty_test = {"train": {"hours": 8}, "validation": {"hours": 1}, "test": {"hours": 0}}
    assert not S.speaker_split_is_usable(empty_test, 0.05)[0]


def test_validation_score_detects_perfect_and_merged_clusters():
    import validate_speaker_clusters as V
    truth = np.array(["a"] * 10 + ["b"] * 10)
    perfect = np.array([0] * 10 + [1] * 10)
    s = V.score(perfect, truth, min_clips=5)
    assert s["ari"] == 1.0 and s["purity"] == 1.0 and s["false_merge_clusters"] == 0 and s["false_split_speakers"] == 0
    merged = np.array([0] * 20)
    s = V.score(merged, truth, min_clips=5)
    assert s["false_merge_clusters"] == 1 and s["purity"] == 0.5
    unassigned = np.array([0] * 10 + [-1] * 10)
    assert V.score(unassigned, truth)["coverage"] == 0.5


def test_extract_caps_padded_batch_size():
    sizes = []

    def recording_encode(waves):
        sizes.append(len(waves) * max(len(w) for w in waves))
        return np.zeros((len(waves), 4), np.float32)

    entries = []
    for i in range(6):
        p = write_wav(Path(sys.modules[__name__].__file__).parent / f"_cap{i}.wav", secs=2.0)
        entries.append({"rec_id": f"c{i}", "manifest_row": i, "audio_path": p.name, "source": "s",
                        "path": p, "reason": None, "duration_s": "2.0"})
    try:
        E.extract(entries, recording_encode, batch_size=32, max_samples=3 * 32000)
    finally:
        for e in entries:
            e["path"].unlink(missing_ok=True)
    assert max(sizes) <= 3 * 32000 and len(sizes) == 2
