"""Shared ML core for the XTTS v2 application suite."""

from xtts_core.config import (
    VRAM_PROFILES,
    EngineConfig,
    SynthesisConfig,
    TrainConfig,
    VRAMProfile,
    get_vram_profile,
)
from xtts_core.engine import XttsEngine

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "EngineConfig",
    "SynthesisConfig",
    "TrainConfig",
    "VRAMProfile",
    "VRAM_PROFILES",
    "get_vram_profile",
    "XttsEngine",
]
