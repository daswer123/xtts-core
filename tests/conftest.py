"""Shared offline test fixtures for xtts-core."""

from __future__ import annotations

import io
from pathlib import Path
import struct
import wave

import pytest


def make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 24000, channels: int = 1) -> bytes:
    """Create a valid 16-bit PCM RIFF/WAVE byte buffer of ``duration_sec`` length."""
    num_frames = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        frame = struct.pack("<h", 1000) * channels
        wav_file.writeframes(frame * num_frames)
    return buf.getvalue()


@pytest.fixture
def wav_factory():
    def _create(path: Path, duration_sec: float = 0.5, sample_rate: int = 24000) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(make_wav_bytes(duration_sec=duration_sec, sample_rate=sample_rate))
        return path

    return _create
