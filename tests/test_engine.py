"""Tests for xtts_core.engine and backends (synthesize, stream, astream, lowvram, switch_model)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence
import wave

import numpy as np
import pytest

from xtts_core.backends.auralis import AuralisBackend, AuralisNotInstalledError
from xtts_core.backends.base import SynthesisResult, TTSBackend, VoiceLatents
from xtts_core.config import EngineConfig, SynthesisConfig
from xtts_core.engine import XttsEngine, float_to_pcm16, make_wav_header


class FakeBackend:
    """In-memory TTSBackend stub for fast offline tests."""

    name = "fake"

    def __init__(self, initial_device: str = "cuda") -> None:
        self._initial_device = initial_device
        self.device = initial_device
        self.is_loaded = False
        self.model_id: str | None = None
        self.device_history: list[str] = []
        self.latent_calls: int = 0
        self.loaded_models: list[str] = []

    def load(self, model_dir: Path, *, model_id: str) -> None:
        self.is_loaded = True
        self.model_id = model_id
        self.device = self._initial_device
        self.loaded_models.append(model_id)

    def unload(self) -> None:
        self.is_loaded = False
        self.model_id = None

    def to_device(self, device: str) -> None:
        self.device = device
        self.device_history.append(device)

    def get_latents(self, wav_paths: Sequence[Path], config: SynthesisConfig) -> VoiceLatents:
        self.latent_calls += 1
        return VoiceLatents(
            gpt_cond_latent=f"{self.model_id}:{len(wav_paths)}",
            speaker_embedding=f"emb:{self.device}",
        )

    def synthesize(self, text: str, latents: VoiceLatents, config: SynthesisConfig) -> SynthesisResult:
        wav = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
        return SynthesisResult(wav=wav, sample_rate=config.sample_rate, latency_seconds=0.01)

    def stream(self, text: str, latents: VoiceLatents, config: SynthesisConfig) -> Iterator[np.ndarray]:
        for idx in range(3):
            yield np.full(800, 0.1 * (idx + 1), dtype=np.float32)


def _seed_local_model(models_dir: Path, name: str) -> None:
    d = models_dir / name
    d.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "model.pth", "vocab.json", "speakers_xtts.pth"):
        (d / fname).write_bytes(b"{}")


def test_engine_synthesize_stream_lowvram_and_switch_model(tmp_path: Path, wav_factory):
    models_dir = tmp_path / "models"
    speakers_dir = tmp_path / "speakers"
    _seed_local_model(models_dir, "m1")
    _seed_local_model(models_dir, "m2")
    wav_factory(speakers_dir / "alice.wav", duration_sec=0.6)

    backend = FakeBackend(initial_device="cuda")
    assert isinstance(backend, TTSBackend)

    cfg = EngineConfig(
        model_dir=models_dir,
        speakers_dir=speakers_dir,
        model_version="m1",
        lowvram=True,
        auto_download=False,
    )
    engine = XttsEngine(cfg, backend=backend)
    engine.load()
    # In lowvram mode, model is moved to CPU right after load
    assert backend.device == "cpu"
    assert backend.device_history == ["cpu"]

    out_wav = tmp_path / "out.wav"
    res = engine.synthesize("Hello, world!", "alice", SynthesisConfig(language="en"), output_path=out_wav)
    assert res.wav.dtype == np.float32
    assert res.duration_seconds == pytest.approx(0.1, abs=1e-4)
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400

    # After synthesize, model must be back on CPU
    assert backend.device == "cpu"
    assert "cuda" in backend.device_history

    # Second call hits VoiceCache (no extra get_latents)
    chunks = list(engine.stream("Stream test.", "alice"))
    assert len(chunks) == 3
    assert backend.latent_calls == 1
    assert backend.device == "cpu"

    # PCM16 streaming with WAV header
    pcm_chunks = list(engine.stream_pcm16("Stream PCM.", "alice", include_wav_header=True))
    assert pcm_chunks[0][:4] == b"RIFF"
    assert len(pcm_chunks) == 4

    # Switching model invalidates effective cache key (new model_id)
    engine.switch_model("m2")
    assert engine.current_model == "m2"
    engine.synthesize("After switch.", "alice")
    assert backend.latent_calls == 2

    engine.unload()
    assert not engine.is_loaded


@pytest.mark.asyncio
async def test_engine_astream_and_astream_pcm16(tmp_path: Path, wav_factory):
    models_dir = tmp_path / "models"
    speakers_dir = tmp_path / "speakers"
    _seed_local_model(models_dir, "m1")
    wav_factory(speakers_dir / "bob.wav", duration_sec=0.5)

    backend = FakeBackend(initial_device="cpu")
    cfg = EngineConfig(
        model_dir=models_dir,
        speakers_dir=speakers_dir,
        model_version="m1",
        auto_download=False,
    )
    engine = XttsEngine(cfg, backend=backend)
    engine.load()

    received: list[np.ndarray] = []
    async for chunk in engine.astream("Async hello!", "bob"):
        received.append(chunk)
    assert len(received) == 3
    assert sum(len(c) for c in received) == 2400

    pcm_parts = [part async for part in engine.astream_pcm16("Async PCM!", "bob", include_wav_header=True)]
    assert pcm_parts[0][:4] == b"RIFF"
    assert len(pcm_parts) == 4


def test_auralis_backend_raises_clear_error_when_missing(tmp_path: Path):
    backend = AuralisBackend()
    with pytest.raises(AuralisNotInstalledError, match=r"xtts-core\[auralis\]"):
        backend.load(tmp_path, model_id="v2.0.2")


def test_pcm16_and_wav_header_helpers():
    header = make_wav_header(sample_rate=24000)
    assert header[:4] == b"RIFF"
    assert header[8:12] == b"WAVE"
    pcm = float_to_pcm16(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
    assert len(pcm) == 6
