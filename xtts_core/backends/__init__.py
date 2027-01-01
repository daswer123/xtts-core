"""Pluggable TTS inference backends for xtts-core."""

from xtts_core.backends.auralis import AuralisBackend, AuralisNotInstalledError
from xtts_core.backends.base import SynthesisResult, TTSBackend, VoiceLatents
from xtts_core.backends.coqui import CoquiXttsBackend

__all__ = [
    "TTSBackend",
    "VoiceLatents",
    "SynthesisResult",
    "CoquiXttsBackend",
    "AuralisBackend",
    "AuralisNotInstalledError",
]
