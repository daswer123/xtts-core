"""Fine-tuned XTTS checkpoint exporter: strips optimizer/DVAE, optional fp16, atomic write + manifest."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

import numpy as np

from xtts_core.compat import safe_torch_load
from xtts_core.models import MANIFEST_FILENAME, ModelManifest, ModelStore


@dataclass(slots=True)
class ExportResult:
    """Result returned by :func:`export_model`."""

    model_path: Path
    manifest_path: Path
    original_size_bytes: int
    exported_size_bytes: int
    stripped_keys: list[str]
    dtype: str


def _convert_weights_to_fp16(weights: dict[str, Any]) -> None:
    """In-place convert floating-point tensors or numpy arrays in a state dict to fp16."""
    for key, value in list(weights.items()):
        if isinstance(value, np.ndarray):
            if np.issubdtype(value.dtype, np.floating):
                weights[key] = value.astype(np.float16)
            continue
        is_floating = getattr(value, "is_floating_point", None)
        half_fn = getattr(value, "half", None)
        if callable(is_floating) and callable(half_fn) and is_floating():
            weights[key] = half_fn()


def _default_checkpoint_loader(path: Path) -> dict[str, Any]:
    return safe_torch_load(path, map_location="cpu")


def _default_checkpoint_saver(checkpoint: dict[str, Any], path: Path) -> None:
    import torch

    torch.save(checkpoint, path)


def export_model(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    model_id: str = "custom",
    base_version: str = "v2.0.2",
    language: str | None = None,
    fp16: bool = False,
    copy_assets: Mapping[str, str | Path] | None = None,
    metadata: dict[str, Any] | None = None,
    remove_source: bool = False,
    loader: Callable[[Path], dict[str, Any]] | None = None,
    saver: Callable[[dict[str, Any], Path], None] | None = None,
) -> ExportResult:
    """Optimize a fine-tuned XTTS checkpoint and write it atomically with ``manifest.json``.

    Steps:
    1. Load checkpoint on CPU via PyTorch 2.6-safe loader.
    2. Strip top-level ``optimizer`` / ``scaler`` state and any ``dvae`` keys inside ``model``.
    3. Optionally downcast floating-point weights to ``fp16``.
    4. Atomically write ``<output_dir>/model.pth`` via ``.part`` + ``os.replace``.
    5. Copy optional companion assets (``config.json``, ``vocab.json``, ``speakers_xtts.pth``, etc.).
    6. Generate and atomically write ``manifest.json``.
    """
    src_path = Path(checkpoint_path)
    if not src_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {src_path}")

    original_size = src_path.stat().st_size
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    load_fn = loader or _default_checkpoint_loader
    save_fn = saver or _default_checkpoint_saver

    checkpoint = load_fn(src_path)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")

    stripped_keys: list[str] = []
    for top_key in ("optimizer", "scaler"):
        if top_key in checkpoint:
            del checkpoint[top_key]
            stripped_keys.append(top_key)

    model_state = checkpoint.get("model")
    if isinstance(model_state, dict):
        for key in list(model_state.keys()):
            if "dvae" in key.lower():
                del model_state[key]
                stripped_keys.append(f"model.{key}")
        if fp16:
            _convert_weights_to_fp16(model_state)

    target_model_path = out_dir / "model.pth"
    part_model_path = out_dir / "model.pth.part"
    try:
        save_fn(checkpoint, part_model_path)
        os.replace(part_model_path, target_model_path)
    except BaseException:
        part_model_path.unlink(missing_ok=True)
        raise

    if copy_assets:
        for dest_name, asset_src in copy_assets.items():
            asset_path = Path(asset_src)
            if asset_path.is_file():
                dest_path = out_dir / dest_name
                if asset_path.resolve() != dest_path.resolve():
                    shutil.copy2(asset_path, dest_path)

    exported_size = target_model_path.stat().st_size
    files_map = {
        entry.name: entry.stat().st_size
        for entry in sorted(out_dir.iterdir(), key=lambda p: p.name)
        if entry.is_file() and entry.name != MANIFEST_FILENAME and not entry.name.endswith(".part")
    }

    dtype_str = "fp16" if fp16 else "fp32"
    manifest = ModelManifest(
        model_id=model_id,
        base_version=base_version,
        language=language,
        dtype=dtype_str,
        files=files_map,
        stripped_keys=stripped_keys,
        metadata={
            "original_size_bytes": original_size,
            "exported_size_bytes": exported_size,
            **(metadata or {}),
        },
    )
    store = ModelStore(out_dir.parent)
    manifest_path = store.write_manifest(out_dir, manifest)

    if remove_source and src_path.resolve() != target_model_path.resolve():
        src_path.unlink(missing_ok=True)

    return ExportResult(
        model_path=target_model_path,
        manifest_path=manifest_path,
        original_size_bytes=original_size,
        exported_size_bytes=exported_size,
        stripped_keys=stripped_keys,
        dtype=dtype_str,
    )
