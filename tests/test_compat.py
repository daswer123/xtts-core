"""Tests for xtts_core.compat (PyTorch 2.6+ compatibility helpers)."""

from __future__ import annotations

import types

from xtts_core.compat import (
    patch_torch_load,
    patch_torchaudio_load,
    register_xtts_safe_globals,
    reset_safe_globals_state,
    safe_torch_load,
    torch_load_weights_only_false,
    unpatch_torch_load,
)


def _make_fake_torch(*, with_weights_only: bool = True, with_safe_globals: bool = True):
    calls: list[dict] = []
    registered: list[object] = []

    if with_weights_only:

        def fake_load(path, map_location=None, weights_only=True):
            calls.append({"path": path, "map_location": map_location, "weights_only": weights_only})
            return {"loaded": path, "weights_only": weights_only}

    else:

        def fake_load(path, map_location=None):
            calls.append({"path": path, "map_location": map_location})
            return {"loaded": path}

    torch_mod = types.SimpleNamespace(load=fake_load)
    if with_safe_globals:
        torch_mod.serialization = types.SimpleNamespace(
            add_safe_globals=lambda items: registered.extend(items)
        )
    return torch_mod, calls, registered


def test_register_xtts_safe_globals_with_extra():
    reset_safe_globals_state()
    torch_mod, _, registered = _make_fake_torch()

    class DummyConfig:
        pass

    added = register_xtts_safe_globals(torch_mod, extra_globals=[DummyConfig], force=True)
    assert DummyConfig in added
    assert DummyConfig in registered


def test_torch_load_weights_only_false_context_manager():
    reset_safe_globals_state()
    torch_mod, calls, _ = _make_fake_torch()
    original_load = torch_mod.load

    with torch_load_weights_only_false(torch_mod):
        res_default = torch_mod.load("model.pth")
        res_explicit = torch_mod.load("strict.pth", weights_only=True)

    assert res_default["weights_only"] is False
    assert res_explicit["weights_only"] is True
    assert torch_mod.load is original_load
    assert len(calls) == 2


def test_torch_load_weights_only_false_noop_on_legacy_torch():
    reset_safe_globals_state()
    torch_mod, calls, _ = _make_fake_torch(with_weights_only=False, with_safe_globals=False)
    original_load = torch_mod.load

    with torch_load_weights_only_false(torch_mod):
        assert torch_mod.load is original_load
        res = torch_mod.load("legacy.pth")

    assert res == {"loaded": "legacy.pth"}
    assert len(calls) == 1


def test_patch_and_unpatch_torch_load_idempotent():
    reset_safe_globals_state()
    torch_mod, calls, _ = _make_fake_torch()
    original_load = torch_mod.load

    assert patch_torch_load(torch_mod) is True
    patched_fn = torch_mod.load
    assert patch_torch_load(torch_mod) is True
    assert torch_mod.load is patched_fn

    out = torch_mod.load("ckpt.pth")
    assert out["weights_only"] is False
    assert len(calls) == 1

    assert unpatch_torch_load(torch_mod) is True
    assert torch_mod.load is original_load
    assert unpatch_torch_load(torch_mod) is False


def test_safe_torch_load_helper():
    reset_safe_globals_state()
    torch_mod, _, _ = _make_fake_torch()
    result = safe_torch_load("weights.pth", map_location="cpu", torch_module=torch_mod)
    assert result == {"loaded": "weights.pth", "weights_only": False}


def test_patch_torchaudio_load_soundfile_fallback(tmp_path):
    import numpy as np
    import soundfile as sf

    wav_path = tmp_path / "sample.wav"
    samples = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    sf.write(wav_path, samples, 24000)

    def broken_load(uri, *args, **kwargs):
        raise ImportError("TorchCodec is required for load_with_torchcodec.")

    fake_ta = types.SimpleNamespace(load=broken_load)
    fake_torch = types.SimpleNamespace(from_numpy=lambda arr: arr)

    assert patch_torchaudio_load(fake_ta, torch_module=fake_torch) is True
    assert patch_torchaudio_load(fake_ta, torch_module=fake_torch) is True  # idempotent

    tensor, sr = fake_ta.load(str(wav_path))
    assert sr == 24000
    assert tensor.shape == (1, 2400)
