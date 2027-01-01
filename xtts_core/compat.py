"""PyTorch 2.6+ serialization compatibility helpers for XTTS checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import inspect
import threading
from typing import Any, Iterator

_TORCH_LOAD_LOCK = threading.RLock()
_SAFE_GLOBALS_REGISTERED = False
_ORIGINAL_PATCHED_LOAD: dict[int, Any] = {}

_XTTS_SAFE_GLOBAL_IMPORTS: tuple[tuple[str, str], ...] = (
    ("TTS.tts.configs.xtts_config", "XttsConfig"),
    ("TTS.tts.models.xtts", "XttsAudioConfig"),
    ("TTS.tts.models.xtts", "XttsArgs"),
    ("TTS.config.shared_configs", "BaseDatasetConfig"),
)


def _resolve_torch(torch_module: Any | None = None) -> Any:
    if torch_module is not None:
        return torch_module
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch ('torch') is required for checkpoint loading and inference. "
            "Install the torch wheel matching your CUDA/CPU platform."
        ) from exc


def reset_safe_globals_state() -> None:
    """Reset cached registration flag (primarily for tests)."""
    global _SAFE_GLOBALS_REGISTERED
    with _TORCH_LOAD_LOCK:
        _SAFE_GLOBALS_REGISTERED = False


def register_xtts_safe_globals(
    torch_module: Any | None = None,
    *,
    extra_globals: list[Any] | tuple[Any, ...] | None = None,
    force: bool = False,
) -> list[Any]:
    """Register XTTS checkpoint config classes with ``torch.serialization.add_safe_globals``.

    Safe to call on older PyTorch versions where ``add_safe_globals`` does not exist
    and when ``TTS`` is not yet installed.
    """
    global _SAFE_GLOBALS_REGISTERED
    with _TORCH_LOAD_LOCK:
        if _SAFE_GLOBALS_REGISTERED and not force and not extra_globals:
            return []

        torch_mod = _resolve_torch(torch_module)
        serialization = getattr(torch_mod, "serialization", None)
        add_safe_globals = getattr(serialization, "add_safe_globals", None)
        if not callable(add_safe_globals):
            _SAFE_GLOBALS_REGISTERED = True
            return []

        candidates: list[Any] = []
        for module_name, attr_name in _XTTS_SAFE_GLOBAL_IMPORTS:
            try:
                module = importlib.import_module(module_name)
                obj = getattr(module, attr_name, None)
                if obj is not None:
                    candidates.append(obj)
            except Exception:
                continue

        if extra_globals:
            for item in extra_globals:
                if item is not None and item not in candidates:
                    candidates.append(item)

        if candidates:
            try:
                add_safe_globals(candidates)
            except Exception:
                pass

        _SAFE_GLOBALS_REGISTERED = True
        return candidates


def _torch_load_supports_weights_only(load_fn: Any) -> bool:
    try:
        sig = inspect.signature(load_fn)
    except (TypeError, ValueError):
        return False
    return "weights_only" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


@contextmanager
def torch_load_weights_only_false(torch_module: Any | None = None) -> Iterator[None]:
    """Temporarily default ``torch.load(..., weights_only=False)`` for legacy XTTS checkpoints.

    Explicitly passed ``weights_only=...`` values are always respected.
    """
    torch_mod = _resolve_torch(torch_module)
    register_xtts_safe_globals(torch_mod)

    with _TORCH_LOAD_LOCK:
        original_load = torch_mod.load
        if not _torch_load_supports_weights_only(original_load):
            yield
            return

        def _compat_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch_mod.load = _compat_load
        try:
            yield
        finally:
            torch_mod.load = original_load


def patch_torch_load(torch_module: Any | None = None) -> bool:
    """Idempotently patch ``torch.load`` to default ``weights_only=False``.

    Returns ``True`` if a patch was installed (or already active), ``False`` if the
    installed ``torch.load`` does not accept ``weights_only``.
    """
    torch_mod = _resolve_torch(torch_module)
    register_xtts_safe_globals(torch_mod)

    with _TORCH_LOAD_LOCK:
        current_load = torch_mod.load
        if getattr(current_load, "_xtts_core_patched", False):
            return True
        if not _torch_load_supports_weights_only(current_load):
            return False

        def _patched_load(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("weights_only", False)
            return current_load(*args, **kwargs)

        _patched_load._xtts_core_patched = True  # type: ignore[attr-defined]
        _ORIGINAL_PATCHED_LOAD[id(torch_mod)] = current_load
        torch_mod.load = _patched_load
        return True


def unpatch_torch_load(torch_module: Any | None = None) -> bool:
    """Restore the original ``torch.load`` if patched by :func:`patch_torch_load`."""
    torch_mod = _resolve_torch(torch_module)
    with _TORCH_LOAD_LOCK:
        original = _ORIGINAL_PATCHED_LOAD.pop(id(torch_mod), None)
        if original is None:
            return False
        torch_mod.load = original
        return True


def safe_torch_load(path: Any, *args: Any, torch_module: Any | None = None, **kwargs: Any) -> Any:
    """Load a checkpoint with ``weights_only=False`` compatibility on PyTorch 2.6+."""
    torch_mod = _resolve_torch(torch_module)
    with torch_load_weights_only_false(torch_mod):
        return torch_mod.load(path, *args, **kwargs)


def patch_torchaudio_load(
    torchaudio_module: Any | None = None,
    torch_module: Any | None = None,
) -> bool:
    """Idempotently wrap ``torchaudio.load`` with a ``soundfile`` fallback.

    ``torchaudio>=2.9`` routes ``torchaudio.load`` through ``torchcodec`` by default,
    which raises ``ImportError`` when ``torchcodec`` (or matching FFmpeg DLLs on Windows)
    is not installed. This wrapper falls back to ``soundfile.read`` transparently.
    """
    with _TORCH_LOAD_LOCK:
        ta_mod = torchaudio_module
        if ta_mod is None:
            try:
                ta_mod = importlib.import_module("torchaudio")
            except ImportError:
                return False

        current_load = getattr(ta_mod, "load", None)
        if not callable(current_load):
            return False
        if getattr(current_load, "_xtts_core_patched", False):
            return True

        def _patched_ta_load(uri: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return current_load(uri, *args, **kwargs)
            except (ImportError, RuntimeError) as exc:
                msg = str(exc).lower()
                if "torchcodec" not in msg and "backend" not in msg:
                    raise
                sf = importlib.import_module("soundfile")
                torch_mod = _resolve_torch(torch_module)
                data, sample_rate = sf.read(uri, dtype="float32", always_2d=True)
                tensor = torch_mod.from_numpy(data.T.copy())
                return tensor, int(sample_rate)

        _patched_ta_load._xtts_core_patched = True  # type: ignore[attr-defined]
        ta_mod.load = _patched_ta_load
        return True
