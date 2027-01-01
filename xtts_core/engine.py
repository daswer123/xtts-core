"""High-level thread-safe XTTS engine facade."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import io
from pathlib import Path
import threading
from typing import AsyncIterator, Iterator, Sequence
import wave

import numpy as np

from xtts_core.backends.auralis import AuralisBackend
from xtts_core.backends.base import SynthesisResult, TTSBackend, VoiceLatents
from xtts_core.backends.coqui import CoquiXttsBackend
from xtts_core.config import EngineConfig, SynthesisConfig
from xtts_core.models import ModelStore, normalize_model_version
from xtts_core.text import clean_text
from xtts_core.voices import VoiceCache, VoiceRegistry


def float_to_pcm16(chunk: np.ndarray) -> bytes:
    """Convert a float32 waveform in ``[-1, 1]`` to little-endian 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(chunk, dtype=np.float32).reshape(-1), -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def make_wav_header(
    *,
    channels: int = 1,
    sample_rate: int = 24000,
    sample_width: int = 2,
) -> bytes:
    """Build a streaming-friendly WAV header with zero payload frames."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(sample_width)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"")
    return buf.getvalue()


def save_wav(path: str | Path, wav: np.ndarray, sample_rate: int = 24000) -> Path:
    """Write a float32 waveform to a 16-bit PCM WAV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pcm = float_to_pcm16(wav)
    with wave.open(str(target), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)
    return target


class XttsEngine:
    """Unified thread-safe facade for XTTS v2 inference, streaming, and model switching."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        backend: TTSBackend | None = None,
        model_store: ModelStore | None = None,
        voice_registry: VoiceRegistry | None = None,
        voice_cache: VoiceCache | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self._lock = threading.RLock()

        self.model_store = model_store or ModelStore(self.config.model_dir)
        self.voice_registry = voice_registry or VoiceRegistry(self.config.speakers_dir)
        self.voice_cache = voice_cache or VoiceCache(
            max_size=self.config.voice_cache_size,
            disk_dir=self.config.voice_cache_dir,
        )
        self.backend: TTSBackend = backend or self._create_backend()
        self._active_device: str | None = None

    def _create_backend(self) -> TTSBackend:
        if self.config.backend == "auralis":
            return AuralisBackend(device=self.config.device)
        return CoquiXttsBackend(
            device=self.config.device,
            dtype=self.config.dtype,
            use_deepspeed=self.config.use_deepspeed,
            compile_decoder=self.config.compile_decoder,
        )

    @property
    def is_loaded(self) -> bool:
        return self.backend.is_loaded

    @property
    def current_model(self) -> str | None:
        return self.backend.model_id

    def load(self, model_version: str | None = None) -> Path:
        """Ensure model files exist and load them into the active backend."""
        with self._lock:
            target = normalize_model_version(model_version or self.config.model_version)
            model_dir = self.model_store.ensure_model(target, download=self.config.auto_download)
            self.backend.load(model_dir, model_id=target)
            self.config.model_version = target
            self._active_device = self.backend.device

            if self.config.lowvram and self._active_device != "cpu":
                self.backend.to_device("cpu")
            return model_dir

    def unload(self) -> None:
        """Unload model weights from memory."""
        with self._lock:
            self.backend.unload()
            self._active_device = None

    def switch_model(self, model_version: str) -> Path:
        """Unload the current model and load ``model_version``."""
        with self._lock:
            target = normalize_model_version(model_version)
            if self.is_loaded and self.current_model == target:
                return self.model_store.get_model_dir(target)
            self.backend.unload()
            return self.load(target)

    @contextmanager
    def _gpu_residency(self) -> Iterator[None]:
        """Temporarily move model to its active accelerator when ``lowvram`` is enabled."""
        if not self.is_loaded:
            raise RuntimeError("XttsEngine model is not loaded. Call engine.load() first.")

        need_restore = self.config.lowvram and self._active_device not in (None, "cpu")
        if need_restore and self._active_device is not None:
            self.backend.to_device(self._active_device)
        try:
            yield
        finally:
            if need_restore:
                self.backend.to_device("cpu")

    def _prepare_text(self, text: str, cfg: SynthesisConfig) -> str:
        prepared = clean_text(text) if cfg.clean_text else str(text or "").strip()
        if not prepared:
            raise ValueError("Input text is empty after cleaning.")
        return prepared

    def get_latents(
        self,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
    ) -> VoiceLatents:
        """Resolve speaker WAVs and fetch (or compute + cache) conditioning latents."""
        cfg = config or SynthesisConfig()
        wav_paths = self.voice_registry.resolve_voice(speaker)
        with self._lock:
            if not self.is_loaded or self.current_model is None:
                raise RuntimeError("XttsEngine model is not loaded. Call engine.load() first.")
            model_id = self.current_model

            def _compute() -> VoiceLatents:
                with self._gpu_residency():
                    return self.backend.get_latents(wav_paths, cfg)

            return self.voice_cache.get_or_compute(model_id, wav_paths, _compute)

    def synthesize(
        self,
        text: str,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
        *,
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        """Synthesize text to a :class:`SynthesisResult` (and optionally save to WAV)."""
        cfg = config or SynthesisConfig()
        prepared = self._prepare_text(text, cfg)
        with self._lock:
            latents = self.get_latents(speaker, cfg)
            with self._gpu_residency():
                result = self.backend.synthesize(prepared, latents, cfg)
            if output_path is not None:
                save_wav(output_path, result.wav, sample_rate=result.sample_rate)
            return result

    def stream(
        self,
        text: str,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 audio chunks synchronously while holding engine lock + lowvram residency."""
        cfg = config or SynthesisConfig()
        prepared = self._prepare_text(text, cfg)
        with self._lock:
            latents = self.get_latents(speaker, cfg)
            with self._gpu_residency():
                yield from self.backend.stream(prepared, latents, cfg)

    def stream_pcm16(
        self,
        text: str,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
        *,
        include_wav_header: bool = False,
    ) -> Iterator[bytes]:
        """Yield 16-bit PCM audio bytes (optionally prefixed with a WAV header)."""
        cfg = config or SynthesisConfig()
        if include_wav_header:
            yield make_wav_header(sample_rate=cfg.sample_rate)
        for chunk in self.stream(text, speaker, cfg):
            yield float_to_pcm16(chunk)

    async def astream(
        self,
        text: str,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
    ) -> AsyncIterator[np.ndarray]:
        """Asynchronously stream float32 audio chunks without blocking the asyncio event loop."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue(maxsize=16)
        cancel_event = threading.Event()

        def _producer() -> None:
            try:
                for chunk in self.stream(text, speaker, config):
                    if cancel_event.is_set():
                        break
                    fut = asyncio.run_coroutine_threadsafe(queue.put(("chunk", chunk)), loop)
                    fut.result()
            except BaseException as exc:
                asyncio.run_coroutine_threadsafe(queue.put(("error", exc)), loop).result()
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(("done", None)), loop).result()

        worker = threading.Thread(target=_producer, daemon=True, name="xtts-core-astream")
        worker.start()

        try:
            while True:
                kind, payload = await queue.get()
                if kind == "chunk":
                    yield payload  # type: ignore[misc]
                elif kind == "error":
                    raise payload  # type: ignore[misc]
                else:
                    break
        finally:
            cancel_event.set()
            worker.join(timeout=5.0)

    async def astream_pcm16(
        self,
        text: str,
        speaker: str | Path | Sequence[str | Path],
        config: SynthesisConfig | None = None,
        *,
        include_wav_header: bool = False,
    ) -> AsyncIterator[bytes]:
        """Asynchronously stream 16-bit PCM bytes (optionally prefixed with a WAV header)."""
        cfg = config or SynthesisConfig()
        if include_wav_header:
            yield make_wav_header(sample_rate=cfg.sample_rate)
        async for chunk in self.astream(text, speaker, cfg):
            yield float_to_pcm16(chunk)

    def __enter__(self) -> XttsEngine:
        if not self.is_loaded:
            self.load()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.unload()
