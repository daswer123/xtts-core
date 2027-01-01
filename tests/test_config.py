"""Tests for xtts_core.config and VRAM_PROFILES."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from xtts_core.config import (
    VRAM_PROFILES,
    EngineConfig,
    SynthesisConfig,
    TrainConfig,
    get_vram_profile,
)


def test_vram_profiles_exist_and_ordered():
    assert set(VRAM_PROFILES.keys()) == {"8gb", "12gb", "24gb"}
    assert VRAM_PROFILES["8gb"].lowvram is True
    assert VRAM_PROFILES["8gb"].batch_size == 2
    assert VRAM_PROFILES["12gb"].lowvram is False
    assert VRAM_PROFILES["12gb"].batch_size == 4
    assert VRAM_PROFILES["24gb"].dtype == "bf16"
    assert VRAM_PROFILES["24gb"].compile_decoder is True

    assert get_vram_profile(8) == VRAM_PROFILES["8gb"]
    assert get_vram_profile("12") == VRAM_PROFILES["12gb"]
    assert get_vram_profile("24GB") == VRAM_PROFILES["24gb"]

    with pytest.raises(ValueError, match="Unknown VRAM profile"):
        get_vram_profile("6gb")


def test_engine_config_from_vram_profile_and_validation():
    cfg = EngineConfig.from_vram_profile("8gb", model_version="v2.0.3", device="cuda:0")
    assert cfg.lowvram is True
    assert cfg.dtype == "fp16"
    assert cfg.vram_profile == "8gb"
    assert cfg.model_version == "v2.0.3"
    assert cfg.device == "cuda:0"

    with pytest.raises(ValidationError):
        EngineConfig(device="tpu:0")


def test_synthesis_config_language_normalization_and_bounds():
    cfg = SynthesisConfig(language="ZH", temperature=0.8, top_p=0.9)
    assert cfg.language == "zh-cn"

    with pytest.raises(ValidationError):
        SynthesisConfig(language="klingon")

    with pytest.raises(ValidationError):
        SynthesisConfig(temperature=0.0)


def test_train_config_from_vram_profile():
    cfg = TrainConfig.from_vram_profile("24gb", language="ru", num_epochs=15)
    assert cfg.batch_size == 8
    assert cfg.grad_accum_steps == 32
    assert cfg.max_audio_length_sec == 15.0
    assert cfg.max_audio_length_frames == int(15.0 * 22050)
    assert cfg.language == "ru"
    assert cfg.num_epochs == 15
