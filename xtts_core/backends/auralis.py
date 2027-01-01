"""Optional Auralis (vLLM-accelerated XTTS) backend for Linux / WSL2."""

from __future__ import annotations

import gc
import importlib
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np

from xtts_core.backends.base import SynthesisResult, VoiceLatents
from xtts_core.config import SynthesisConfig


class AuralisNotInstalledError(ImportError):
    """Raised when AuralisBackend is used without the optional ``[auralis]`` extra."""


def _import_auralis() -> Any:
    try:
        return importlib.import_module("auralis")
    except ImportError as exc:
        raise AuralisNotInstalledError(
            "Auralis backend requires the optional extra: "
            "pip install 'xtts-core[auralis]' (supported on Linux / WSL2 with CUDA)."
        ) from exc


def _to_float32_numpy(data: Any) -> np.ndarray:
    if hasattr(data, "array"):
        arr = np.asarray(data.array, dtype=np.float32)
    elif hasattr(data, "detach"):
        arr = data.detach().cpu().float().numpy()
    else:
        arr = np.asarray(data, dtype=np.float32)
    return np.clip(arr.reshape(-1), -1.0, 1.0)


class AuralisBackend:
    """Lazy-imported Auralis (vLLM) backend for high-throughput XTTS inference on Linux/WSL2."""

    name: str = "auralis"

    def __init__(self, *, device: str = "cuda", max_concurrency: int = 4) -> None:
        self.device = device
        self.max_concurrency = max_concurrency
        self._engine: Any = None
        self.model_id: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def load(self, model_dir: Path, *, model_id: str) -> None:
        auralis = _import_auralis()
        tts_cls = getattr(auralis, "TTS", None)
        if tts_cls is None:
            raise AuralisNotInstalledError("Installed 'auralis' package does not expose 'TTS'.")

        if self.is_loaded:
            self.unload()

        engine = tts_cls(scheduler_max_concurrency=self.max_concurrency)
        self._engine = engine.from_pretrained(str(model_dir))
        self.model_id = model_id

    def unload(self) -> None:
        if self._engine is not None:
            shutdown = getattr(self._engine, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception:
                    pass
            self._engine = None
        self.model_id = None
        gc.collect()

    def to_device(self, device: str) -> None:
        # Auralis manages vLLM GPU residency internally.
        self.device = device

    def _ensure_loaded(self) -> None:
        if self._engine is None:
            raise RuntimeError("AuralisBackend is not loaded. Call load() first.")

    def get_latents(self, wav_paths: Sequence[Path], config: SynthesisConfig) -> VoiceLatents:
        # Auralis computes and caches speaker conditioning internally from file paths.
        return VoiceLatents(
            gpt_cond_latent=[str(p) for p in wav_paths],
            speaker_embedding=None,
        )

    def synthesize(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> SynthesisResult:
        self._ensure_loaded()
        auralis = _import_auralis()
        req_cls = getattr(auralis, "TTSRequest", None)
        start = time.perf_counter()

        request = (
            req_cls(
                text=text,
                speaker_files=latents.gpt_cond_latent,
                language=config.language,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                stream=False,
            )
            if req_cls is not None
            else {"text": text, "speaker_files": latents.gpt_cond_latent, "language": config.language}
        )
        output = self._engine.generate_speech(request)
        wav = _to_float32_numpy(output)
        sr = int(getattr(output, "sample_rate", config.sample_rate))
        return SynthesisResult(
            wav=wav,
            sample_rate=sr,
            latency_seconds=time.perf_counter() - start,
        )

    def stream(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> Iterator[np.ndarray]:
        self._ensure_loaded()
        auralis = _import_auralis()
        req_cls = getattr(auralis, "TTSRequest", None)

        request = (
            req_cls(
                text=text,
                speaker_files=latents.gpt_cond_latent,
                language=config.language,
                temperature=config.temperature,
                top_p=config.top_p,
                top_k=config.top_k,
                repetition_penalty=config.repetition_penalty,
                stream=True,
            )
            if req_cls is not None
            else {"text": text, "speaker_files": latents.gpt_cond_latent, "language": config.language, "stream": True}
        )
        for chunk in self._engine.generate_speech(request):
            yield _to_float32_numpy(chunk)
