"""Backend protocol and shared synthesis data structures."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence, runtime_checkable

import numpy as np

from xtts_core.config import SynthesisConfig


@dataclass(slots=True)
class VoiceLatents:
    """Speaker conditioning tensors produced by a backend."""

    gpt_cond_latent: Any
    speaker_embedding: Any


@dataclass(slots=True)
class SynthesisResult:
    """Synthesized float32 audio waveform and metadata."""

    wav: np.ndarray
    sample_rate: int = 24000
    latency_seconds: float = 0.0

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(len(self.wav)) / float(self.sample_rate)


@runtime_checkable
class TTSBackend(Protocol):
    """Protocol implemented by inference backends (Coqui XTTS, Auralis, mocks)."""

    name: str
    is_loaded: bool
    model_id: str | None
    device: str

    def load(self, model_dir: Path, *, model_id: str) -> None:
        """Load model weights from ``model_dir``."""
        ...

    def unload(self) -> None:
        """Release model weights and free accelerator memory."""
        ...

    def to_device(self, device: str) -> None:
        """Move loaded model between devices (used by lowvram offloading)."""
        ...

    def get_latents(self, wav_paths: Sequence[Path], config: SynthesisConfig) -> VoiceLatents:
        """Compute speaker conditioning latents from reference WAV files."""
        ...

    def synthesize(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> SynthesisResult:
        """Synthesize full waveform as 1-D float32 numpy array in ``[-1, 1]``."""
        ...

    def stream(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> Iterator[np.ndarray]:
        """Yield 1-D float32 numpy audio chunks in ``[-1, 1]``."""
        ...
