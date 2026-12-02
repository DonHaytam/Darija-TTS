"""Déduplication multi-critères.

Critères couverts :
  1. doublons **exacts** du texte (clé arabe pliée + clé latine pliée) ;
  2. fichiers audio **identiques** (empreinte MD5) ;
  3. phrases **très similaires** (MinHash + LSH sur shingles de caractères) ;
  4. **même enregistrement** apparaissant dans plusieurs sources
     (empreinte audio identique + texte identique mais source différente) ;
  5. **répétitions excessives** d'une même phrase dans le corpus.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..text.tokenize import char_jaccard, char_shingles, minhash_shingles
from ..utils import md5_file


# --------------------------------------------------------------------------- #
# Empreinte audio
# --------------------------------------------------------------------------- #
def audio_md5(path: str | Path) -> str:
    return md5_file(path)


def spectral_fingerprint(path: str | Path, n_bands: int = 48, n_fft: int = 512) -> Optional[np.ndarray]:
    """Empreinte spectrale robuste : moyenne d'énergie par bandes mel-like."""
    from ..audio.io import AudioError, load_audio, to_mono

    try:
        data, sr = load_audio(path)
    except Exception:
        return None
    mono = to_mono(data)
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    try:
        from scipy import signal as sp_signal

        freqs, times, Zxx = sp_signal.stft(mono, fs=sr, nperseg=n_fft, noverlap=n_fft // 2)
        mag = np.abs(Zxx)
    except Exception:  # pragma: no cover
        mag = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(mono, n_fft)[:: n_fft // 2],
                                 axis=-1)).T
    if mag.size == 0:
        return None
    n_rows = mag.shape[0]
    edges = np.linspace(0, n_rows, n_bands + 1).astype(int)
    bands = []
    for i in range(n_bands):
        seg = mag[edges[i] : max(edges[i] + 1, edges[i + 1])]
        bands.append(float(np.mean(seg)) if seg.size else 0.0)
    vec = np.asarray(bands, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def fingerprint_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return 0.0
    if a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


# --------------------------------------------------------------------------- #
# Index LSH
# --------------------------------------------------------------------------- #
class MinHashIndex:
    """Index LSH (banding) pour la détection de quasi-doublons."""

    def __init__(self, num_perm: int = 128, band_size: int = 16):
        self.num_perm = num_perm
        self.band_size = band_size
        self.buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)
        self.signatures: Dict[str, Tuple[int, ...]] = {}

    def _bands(self, sig: Sequence[int]) -> List[Tuple[int, int]]:
        bands = []
        for b in range(0, self.num_perm - self.band_size + 1, self.band_size):
            key = hashlib.md5(
                ",".join(str(x) for x in sig[b : b + self.band_size]).encode()
            ).hexdigest()
            bands.append((b, int(key[:16], 16)))
        return bands

    def add(self, key: str, text: str, shingle_size: int = 3) -> None:
        sig = minhash_shingles(text, shingle_size, self.num_perm)
        self.signatures[key] = sig
        for band in self._bands(sig):
            self.buckets[band].append(key)

    def query(self, text: str, shingle_size: int = 3) -> List[str]:
        sig = minhash_shingles(text, shingle_size, self.num_perm)
        candidates: set[str] = set()
        for band in self._bands(sig):
            candidates.update(self.buckets.get(band, []))
        return sorted(candidates)


# --------------------------------------------------------------------------- #
# Résultat
# --------------------------------------------------------------------------- #
@dataclass
class DuplicateGroup:
    key: str
    member_ids: List[str]
    reason: str
    similarity: float = 1.0
    keep_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "group_key": self.key,
            "member_ids": ";".join(self.member_ids),
            "n_members": len(self.member_ids),
            "reason": self.reason,
            "similarity": round(self.similarity, 4),
            "keep_id": self.keep_id,
            **self.extra,
        }


@dataclass
class DedupResult:
    groups: List[DuplicateGroup] = field(default_factory=list)
    duplicate_ids: List[str] = field(default_factory=list)
    keep_ids: List[str] = field(default_factory=list)
    phrase_counts: Dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_groups": len(self.groups),
            "n_duplicates": len(self.duplicate_ids),
            "n_kept": len(self.keep_ids),
            "groups": [g.as_dict() for g in self.groups],
        }


# --------------------------------------------------------------------------- #
# Déduplicateur
# --------------------------------------------------------------------------- #
class Deduplicator:
    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        self.threshold = float(cfg.get("fuzzy_threshold", 0.85))
        self.shingle = int(cfg.get("shingle_size", 3))
        self.num_perm = int(cfg.get("minhash_perms", 128))
        self.band = int(cfg.get("band_size", 16))
        self.max_occurrences = int(cfg.get("max_phrase_occurrences", 5))
        self.detect_audio = bool(cfg.get("detect_identical_audio", True))
        self.detect_similar_audio = bool(cfg.get("detect_similar_audio", True))
        self.audio_threshold = float(cfg.get("spectral_match_threshold", 0.97))

        self.index = MinHashIndex(self.num_perm, self.band)
        self._by_key: Dict[str, List[str]] = defaultdict(list)
        self._by_roman: Dict[str, List[str]] = defaultdict(list)
        self._by_md5: Dict[str, List[str]] = defaultdict(list)
        self._fingerprints: Dict[str, np.ndarray] = {}
        self._texts: Dict[str, str] = {}
        self._meta: Dict[str, Dict[str, Any]] = {}

    # -- indexation --------------------------------------------------------- #
    def add(self, sample_id: str, text: str, text_key: str, text_key_roman: str = "",
            audio_path: Optional[str] = None, source: str = "",
            audio_md5: Optional[str] = None, fingerprint: Optional[np.ndarray] = None,
            speaker_id: str = "") -> None:
        self._texts[sample_id] = text or ""
        self._meta[sample_id] = {"source": source, "speaker_id": speaker_id}
        if text_key:
            self._by_key[text_key].append(sample_id)
        if text_key_roman:
            self._by_roman[text_key_roman].append(sample_id)
        self.index.add(sample_id, text or "", self.shingle)
        if self.detect_audio and audio_path:
            digest = audio_md5 or audio_md5_of(audio_path)
            if digest:
                self._by_md5[digest].append(sample_id)
            if self.detect_similar_audio:
                fp = fingerprint if fingerprint is not None else spectral_fingerprint(audio_path)
                if fp is not None:
                    self._fingerprints[sample_id] = fp

    # -- analyse ------------------------------------------------------------ #
    def run(self) -> DedupResult:
        result = DedupResult()
        assigned: set[str] = set()

        # 1. doublons exacts (texte arabe)
        for key, ids in self._by_key.items():
            if len(ids) > 1 and not (assigned & set(ids)):
                group = self._make_group("exact_text", ids, 1.0)
                result.groups.append(group)
                assigned.update(group.member_ids)
                result.duplicate_ids.extend(group.member_ids[1:])

        # 2. doublons exacts (clé latine / arabizi)
        for key, ids in self._by_roman.items():
            if len(ids) > 1 and not (assigned & set(ids)):
                group = self._make_group("exact_text_roman", ids, 1.0)
                result.groups.append(group)
                assigned.update(group.member_ids)
                result.duplicate_ids.extend(group.member_ids[1:])

        # 3. fichiers audio identiques
        if self.detect_audio:
            for digest, ids in self._by_md5.items():
                if len(ids) > 1 and not (assigned & set(ids)):
                    sources = {self._meta.get(i, {}).get("source", "") for i in ids}
                    reason = "identical_audio_cross_source" if len(sources) > 1 else "identical_audio"
                    group = self._make_group(reason, ids, 1.0)
                    result.groups.append(group)
                    assigned.update(group.member_ids)
                    result.duplicate_ids.extend(group.member_ids[1:])

        # 4. quasi-doublons de texte
        for sample_id in self._texts:
            if sample_id in assigned:
                continue
            candidates = self.index.query(self._texts[sample_id], self.shingle)
            best: Tuple[float, List[str]] = (0.0, [])
            for cand in candidates:
                if cand in assigned or cand == sample_id:
                    continue
                sim = char_jaccard(self._texts[sample_id], self._texts[cand], self.shingle)
                if sim > best[0]:
                    best = (sim, [cand])
                elif sim == best[0] and sim > 0:
                    best[1].append(cand)
            if best[0] >= self.threshold:
                group = self._make_group("near_duplicate_text", [sample_id] + best[1], best[0])
                result.groups.append(group)
                assigned.update(group.member_ids)
                result.duplicate_ids.extend(group.member_ids[1:])

        # 5. empreintes audio proches (même enregistrement, encodage différent)
        if self.detect_similar_audio and len(self._fingerprints) > 1:
            ids = list(self._fingerprints)
            for i, a in enumerate(ids):
                if a in assigned:
                    continue
                for b in ids[i + 1 :]:
                    if b in assigned:
                        continue
                    sim = fingerprint_similarity(self._fingerprints[a], self._fingerprints[b])
                    if sim >= self.audio_threshold:
                        sources = {self._meta.get(x, {}).get("source", "") for x in (a, b)}
                        reason = "similar_audio_cross_source" if len(sources) > 1 else "similar_audio"
                        group = self._make_group(reason, [a, b], sim)
                        result.groups.append(group)
                        assigned.update(group.member_ids)
                        result.duplicate_ids.extend(group.member_ids[1:])

        # 6. répétitions excessives
        for key, ids in self._by_key.items():
            if len(ids) > self.max_occurrences:
                result.groups.append(
                    DuplicateGroup(
                        key=key,
                        member_ids=ids,
                        reason="excessive_repetition",
                        similarity=1.0,
                        keep_id=ids[0],
                        extra={"n_occurrences": len(ids)},
                    )
                )

        result.duplicate_ids = sorted(set(result.duplicate_ids))
        result.keep_ids = sorted(set(self._texts) - set(result.duplicate_ids))
        result.phrase_counts = {k: len(v) for k, v in self._by_key.items()}
        return result

    def _make_group(self, reason: str, ids: Sequence[str], similarity: float) -> DuplicateGroup:
        # on conserve l'échantillon le plus "riche" : audio présent + source
        # privilégiée + durée la plus longue
        ordered = sorted(
            ids,
            key=lambda i: (
                0 if self._meta.get(i, {}).get("source", "").startswith("recording") else 1,
                len(self._texts.get(i, "")),
            ),
        )
        speakers = {i: self._meta.get(i, {}).get("speaker_id", "") for i in ordered}
        return DuplicateGroup(
            key=ordered[0],
            member_ids=list(ordered),
            reason=reason,
            similarity=similarity,
            keep_id=ordered[0],
            extra={
                "speakers": ";".join(sorted({s for s in speakers.values() if s})),
                "n_speakers": len({s for s in speakers.values() if s}),
                "sources": ";".join(sorted({self._meta.get(i, {}).get("source", "") for i in ordered})),
            },
        )


def audio_md5_of(path: str | Path) -> Optional[str]:
    try:
        return audio_md5(path)
    except Exception:
        return None


def duplicate_report_rows(result: DedupResult) -> List[Dict[str, Any]]:
    return [g.as_dict() for g in result.groups]
