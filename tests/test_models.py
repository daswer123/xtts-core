"""Tests for xtts_core.models (ModelStore, atomic download, manifest.json)."""

from __future__ import annotations

from pathlib import Path

import pytest

from xtts_core.models import ModelManifest, ModelStore, atomic_download, normalize_model_version


class _FakeResponse:
    def __init__(self, chunks: list[bytes], *, fail_midway: bool = False):
        self._chunks = chunks
        self._fail_midway = fail_midway
        self.headers = {"content-length": str(sum(len(c) for c in chunks))}

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 65536):
        for idx, chunk in enumerate(self._chunks):
            if self._fail_midway and idx == 1:
                raise ConnectionError("network drop")
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeSession:
    def __init__(self, *, fail_midway: bool = False):
        self.fail_midway = fail_midway
        self.requested_urls: list[str] = []

    def get(self, url: str, stream: bool = True, timeout: float = 30.0):
        self.requested_urls.append(url)
        payload = f"data-for:{url}".encode("utf-8")
        mid = len(payload) // 2
        return _FakeResponse([payload[:mid], payload[mid:]], fail_midway=self.fail_midway)


def test_atomic_download_success_and_cleanup_on_failure(tmp_path: Path):
    dest = tmp_path / "model.pth"
    events: list[tuple[str, int, int]] = []
    session = _FakeSession()

    atomic_download(
        "https://example.test/model.pth",
        dest,
        session=session,
        progress_callback=lambda name, done, total: events.append((name, done, total)),
    )
    assert dest.is_file()
    assert not (tmp_path / "model.pth.part").exists()
    assert events and events[-1][1] == events[-1][2]

    bad_dest = tmp_path / "broken.pth"
    with pytest.raises(ConnectionError, match="network drop"):
        atomic_download(
            "https://example.test/broken.pth",
            bad_dest,
            session=_FakeSession(fail_midway=True),
        )
    assert not bad_dest.exists()
    assert not (tmp_path / "broken.pth.part").exists()


def test_model_store_ensure_model_manifest_and_list(tmp_path: Path):
    session = _FakeSession()
    store = ModelStore(tmp_path / "models", session=session)

    assert normalize_model_version("2.0.2") == "v2.0.2"
    model_dir = store.ensure_model("2.0.2")
    assert model_dir == (tmp_path / "models" / "v2.0.2").resolve()
    assert len(session.requested_urls) == 4
    assert (model_dir / "manifest.json").is_file()

    # Second call should not re-download anything
    store.ensure_model("v2.0.2")
    assert len(session.requested_urls) == 4

    manifest = store.read_manifest("v2.0.2")
    assert manifest is not None
    assert manifest.model_id == "v2.0.2"
    assert set(manifest.files.keys()) == {"config.json", "model.pth", "vocab.json", "speakers_xtts.pth"}

    # Add a local fine-tuned model
    custom_dir = tmp_path / "models" / "my_voice"
    custom_dir.mkdir(parents=True)
    for fname in ("config.json", "model.pth", "vocab.json"):
        (custom_dir / fname).write_bytes(b"ok")
    store.write_manifest(custom_dir, ModelManifest(model_id="my_voice", language="ru", dtype="fp16"))

    models = store.list_models()
    by_name = {m.name: m for m in models}
    assert set(by_name.keys()) == {"my_voice", "v2.0.2"}
    assert by_name["my_voice"].is_complete is True
    assert by_name["my_voice"].is_official is False
    assert by_name["my_voice"].manifest is not None
    assert by_name["my_voice"].manifest.dtype == "fp16"


def test_model_store_base_models_and_traversal_guard(tmp_path: Path):
    session = _FakeSession()
    store = ModelStore(tmp_path / "models", session=session)

    assets = store.ensure_base_models("v2.0.2", include_dvae=True)
    assert set(assets.keys()) == {
        "config.json",
        "model.pth",
        "vocab.json",
        "speakers_xtts.pth",
        "dvae.pth",
        "mel_stats.pth",
    }
    assert all(p.is_file() for p in assets.values())
    # base_models directory must not appear in list_models()
    assert store.list_models() == []

    with pytest.raises(ValueError, match="Invalid model identifier"):
        store.get_model_dir("../escape")
