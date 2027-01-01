"""Lazy-loaded XTTS v2 fine-tuning utilities (optional extra ``[train]``)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DatasetBuilder": ("xtts_core.train.dataset", "DatasetBuilder"),
    "DatasetBuildResult": ("xtts_core.train.dataset", "DatasetBuildResult"),
    "list_audio_files": ("xtts_core.train.dataset", "list_audio_files"),
    "GPTFineTuner": ("xtts_core.train.gpt_trainer", "GPTFineTuner"),
    "TrainProgressEvent": ("xtts_core.train.gpt_trainer", "TrainProgressEvent"),
    "TrainResult": ("xtts_core.train.gpt_trainer", "TrainResult"),
    "find_latest_checkpoint": ("xtts_core.train.gpt_trainer", "find_latest_checkpoint"),
    "ExportResult": ("xtts_core.train.export", "ExportResult"),
    "export_model": ("xtts_core.train.export", "export_model"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'xtts_core.train' has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
