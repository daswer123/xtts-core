"""Pydantic v2 configuration models and VRAM presets for xtts-core."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from xtts_core.text import normalize_language

DTypeOption = Literal["auto", "fp16", "bf16", "fp32"]
BackendOption = Literal["coqui", "auralis"]
VRAMProfileName = Literal["8gb", "12gb", "24gb"]


class VRAMProfile(BaseModel):
    """Hardware-tuned defaults for XTTS inference and GPT fine-tuning."""

    model_config = ConfigDict(frozen=True)

    name: VRAMProfileName
    vram_gb: int = Field(ge=4)
    batch_size: int = Field(ge=1)
    grad_accum_steps: int = Field(ge=1)
    max_audio_length_sec: float = Field(gt=0.5)
    dtype: DTypeOption
    lowvram: bool
    compile_decoder: bool = False
    description: str


VRAM_PROFILES: dict[VRAMProfileName, VRAMProfile] = {
    "8gb": VRAMProfile(
        name="8gb",
        vram_gb=8,
        batch_size=2,
        grad_accum_steps=126,
        max_audio_length_sec=11.0,
        dtype="fp16",
        lowvram=True,
        compile_decoder=False,
        description="8 GB VRAM (e.g. RTX 3060 Ti / 4060): lowvram offloading, fp16, batch_size=2",
    ),
    "12gb": VRAMProfile(
        name="12gb",
        vram_gb=12,
        batch_size=4,
        grad_accum_steps=63,
        max_audio_length_sec=11.6,
        dtype="fp16",
        lowvram=False,
        compile_decoder=False,
        description="12 GB VRAM (e.g. RTX 3060 12G / 4070): resident GPU model, fp16, batch_size=4",
    ),
    "24gb": VRAMProfile(
        name="24gb",
        vram_gb=24,
        batch_size=8,
        grad_accum_steps=32,
        max_audio_length_sec=15.0,
        dtype="bf16",
        lowvram=False,
        compile_decoder=True,
        description="24 GB+ VRAM (e.g. RTX 3090 / 4090): resident bf16, optional decoder compile, batch_size=8",
    ),
}


def get_vram_profile(profile: str | int) -> VRAMProfile:
    """Resolve a VRAM profile by name ('8gb', '12gb', '24gb') or integer GB."""
    if isinstance(profile, int):
        key = f"{profile}gb"
    else:
        key = str(profile).strip().lower()
        if key.isdigit():
            key = f"{key}gb"
    if key not in VRAM_PROFILES:
        valid = ", ".join(VRAM_PROFILES)
        raise ValueError(f"Unknown VRAM profile {profile!r}. Choose from: {valid}")
    return VRAM_PROFILES[key]  # type: ignore[index]


class EngineConfig(BaseModel):
    """Configuration for :class:`xtts_core.XttsEngine`."""

    model_config = ConfigDict(validate_assignment=True)

    backend: BackendOption = "coqui"
    model_dir: Path = Path("./models")
    speakers_dir: Path = Path("./speakers")
    model_version: str = "v2.0.2"
    device: str = "auto"
    dtype: DTypeOption = "auto"
    lowvram: bool = False
    use_deepspeed: bool = False
    compile_decoder: bool = False
    voice_cache_size: int = Field(default=64, ge=1, le=4096)
    voice_cache_dir: Path | None = None
    auto_download: bool = True
    vram_profile: VRAMProfileName | None = None

    @field_validator("device")
    @classmethod
    def _validate_device(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized in {"auto", "cpu", "cuda", "mps"} or normalized.startswith("cuda:"):
            return normalized
        raise ValueError(
            f"Invalid device {value!r}. Expected 'auto', 'cpu', 'mps', 'cuda', or 'cuda:<idx>'."
        )

    @classmethod
    def from_vram_profile(cls, profile: str | int, **overrides: object) -> EngineConfig:
        """Build an :class:`EngineConfig` seeded from a named VRAM profile."""
        preset = get_vram_profile(profile)
        data: dict[str, object] = {
            "dtype": preset.dtype,
            "lowvram": preset.lowvram,
            "compile_decoder": preset.compile_decoder,
            "vram_profile": preset.name,
        }
        data.update(overrides)
        return cls(**data)  # type: ignore[arg-type]


class SynthesisConfig(BaseModel):
    """Parameters controlling XTTS synthesis and streaming."""

    model_config = ConfigDict(validate_assignment=True)

    language: str = "en"
    temperature: float = Field(default=0.75, gt=0.0, le=2.0)
    length_penalty: float = Field(default=1.0, gt=0.0, le=5.0)
    repetition_penalty: float = Field(default=5.0, ge=1.0, le=20.0)
    top_k: int = Field(default=50, ge=1, le=200)
    top_p: float = Field(default=0.85, gt=0.0, le=1.0)
    speed: float = Field(default=1.0, gt=0.1, le=3.0)
    enable_text_splitting: bool = True
    stream_chunk_size: int = Field(default=20, ge=1, le=500)
    overlap_wav_len: int = Field(default=1024, ge=0, le=16384)
    gpt_cond_len: int = Field(default=30, ge=1, le=120)
    max_ref_len: int = Field(default=60, ge=1, le=300)
    sound_norm_refs: bool = False
    clean_text: bool = True
    sample_rate: int = Field(default=24000, ge=8000, le=48000)

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return normalize_language(value)


class TrainConfig(BaseModel):
    """Configuration for XTTS GPT fine-tuning."""

    model_config = ConfigDict(validate_assignment=True)

    base_version: str = "v2.0.2"
    language: str = "en"
    output_dir: Path = Path("./training_output")
    base_models_dir: Path = Path("./base_models")
    custom_model_path: Path | None = None
    num_epochs: int = Field(default=10, ge=1, le=1000)
    batch_size: int = Field(default=4, ge=1, le=512)
    grad_accum_steps: int = Field(default=63, ge=1, le=512)
    max_audio_length_sec: float = Field(default=11.6, gt=0.5, le=30.0)
    learning_rate: float = Field(default=5e-6, gt=0.0, le=1e-2)
    save_step: int = Field(default=1000, ge=1)
    save_n_checkpoints: int = Field(default=2, ge=1, le=50)
    resume: bool = True
    vram_profile: VRAMProfileName | None = None

    @field_validator("language")
    @classmethod
    def _validate_language(cls, value: str) -> str:
        return normalize_language(value)

    @property
    def max_audio_length_frames(self) -> int:
        """Maximum audio length in 22.05 kHz DVAE frames."""
        return int(self.max_audio_length_sec * 22050)

    @classmethod
    def from_vram_profile(cls, profile: str | int, **overrides: object) -> TrainConfig:
        """Build a :class:`TrainConfig` seeded from a named VRAM profile."""
        preset = get_vram_profile(profile)
        data: dict[str, object] = {
            "batch_size": preset.batch_size,
            "grad_accum_steps": preset.grad_accum_steps,
            "max_audio_length_sec": preset.max_audio_length_sec,
            "vram_profile": preset.name,
        }
        data.update(overrides)
        return cls(**data)  # type: ignore[arg-type]
