"""Tests for xtts_core.voices (WAV validation, path traversal guard, VoiceCache)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.conftest import make_wav_bytes
from xtts_core.voices import (
    InvalidVoiceSampleError,
    VoiceCache,
    VoiceRegistry,
    normalize_voice_id,
    resolve_safe_path,
    validate_wav_bytes,
)


def test_wav_validation_accepts_valid_and_rejects_short_or_corrupt():
    valid = make_wav_bytes(duration_sec=0.5)
    assert validate_wav_bytes(valid) == pytest.approx(0.5, abs=0.01)

    too_short = make_wav_bytes(duration_sec=0.1)
    with pytest.raises(InvalidVoiceSampleError, match="shorter than"):
        validate_wav_bytes(too_short)

    with pytest.raises(InvalidVoiceSampleError, match="RIFF/WAVE"):
        validate_wav_bytes(b"NOT_A_WAV_FILE_PAYLOAD")

    with pytest.raises(InvalidVoiceSampleError, match="empty"):
        validate_wav_bytes(b"")


def test_path_traversal_and_voice_id_guards(tmp_path: Path):
    assert normalize_voice_id("alice.wav") == "alice"
    assert normalize_voice_id("narrator_01-v2") == "narrator_01-v2"

    for bad_id in ("../secret", "a/b", r"a\b", "..", ".hidden", ""):
        with pytest.raises(ValueError):
            normalize_voice_id(bad_id)

    for bad_path in ("../etc/passwd", "/etc/passwd", "sub/../../escape.wav", "bad\x00.wav"):
        with pytest.raises(ValueError):
            resolve_safe_path(tmp_path, bad_path)


def test_voice_registry_save_list_resolve_delete(tmp_path: Path, wav_factory):
    reg = VoiceRegistry(tmp_path / "speakers")
    saved = reg.save_voice_bytes("hero", make_wav_bytes(0.6))
    assert saved.is_file()

    # Multi-sample speaker directory with one valid + one too-short clip
    wav_factory(tmp_path / "speakers" / "multi" / "good.wav", duration_sec=0.8)
    wav_factory(tmp_path / "speakers" / "multi" / "short.wav", duration_sec=0.1)

    assert reg.list_voices() == ["hero", "multi"]
    resolved_multi = reg.resolve_voice("multi")
    assert [p.name for p in resolved_multi] == ["good.wav"]

    with pytest.raises(ValueError):
        reg.resolve_voice("../outside.wav")

    assert reg.delete_voice("hero") == saved
    assert reg.delete_voice("hero") is None


def test_voice_cache_lru_mtime_invalidation_and_disk_persistence(tmp_path: Path, wav_factory):
    wav_a = wav_factory(tmp_path / "a.wav", duration_sec=0.5)
    wav_b = wav_factory(tmp_path / "b.wav", duration_sec=0.5)
    wav_c = wav_factory(tmp_path / "c.wav", duration_sec=0.5)

    disk_dir = tmp_path / "cache"
    cache = VoiceCache(
        max_size=2,
        disk_dir=disk_dir,
        serializer=lambda val, p: p.write_text(json.dumps(val), encoding="utf-8"),
        deserializer=lambda p: json.loads(p.read_text(encoding="utf-8")),
    )

    calls = 0

    def compute(tag: str):
        nonlocal calls
        calls += 1
        return {"tag": tag, "n": calls}

    v1 = cache.get_or_compute("v2.0.2", [wav_a], lambda: compute("a"))
    v1_again = cache.get_or_compute("v2.0.2", [wav_a], lambda: compute("a"))
    assert v1 == v1_again
    assert calls == 1

    # Different model_id must miss
    v_other_model = cache.get_or_compute("v2.0.3", [wav_a], lambda: compute("a-203"))
    assert v_other_model["tag"] == "a-203"
    assert calls == 2

    # Mutating mtime_ns invalidates cache key
    st = wav_a.stat()
    os.utime(wav_a, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    v1_recomputed = cache.get_or_compute("v2.0.2", [wav_a], lambda: compute("a-new"))
    assert v1_recomputed["tag"] == "a-new"
    assert calls == 3

    # LRU eviction from RAM, still recoverable from disk
    cache.set("v2.0.2", [wav_b], {"tag": "b"})
    cache.set("v2.0.2", [wav_c], {"tag": "c"})
    assert cache.stats()["size"] == 2
    assert cache.get("v2.0.2", [wav_a]) == v1_recomputed
