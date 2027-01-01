"""Tests for xtts_core.train (DatasetBuilder, checkpoint discovery, export_model)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import pickle
import types

import numpy as np
import pytest

from xtts_core.train.dataset import DatasetBuilder, create_whisper_model
from xtts_core.train.export import export_model
from xtts_core.train.gpt_trainer import find_latest_checkpoint


class _FakeASR:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def transcribe(self, audio_path: str, **kwargs):
        self.calls.append(audio_path)
        words = [
            types.SimpleNamespace(word="Hello", start=0.1, end=0.5),
            types.SimpleNamespace(word=" world.", start=0.55, end=1.1),
            types.SimpleNamespace(word=" Second", start=1.2, end=1.6),
            types.SimpleNamespace(word=" sentence!", start=1.65, end=2.2),
        ]
        return [types.SimpleNamespace(words=words)], None


def test_create_whisper_model_compute_type_fallback():
    tried: list[str] = []

    class FlakyWhisper:
        def __init__(self, model_name, device, compute_type):
            tried.append(compute_type)
            if compute_type in {"float16", "int8_float16"}:
                raise ValueError(f"{compute_type} unsupported")
            self.compute_type = compute_type

    model = create_whisper_model(
        "large-v3",
        device="cuda",
        compute_type="auto",
        whisper_cls=FlakyWhisper,
    )
    assert model.compute_type == "int8"
    assert tried == ["float16", "int8_float16", "int8"]


def test_dataset_builder_idempotent_skip_preserves_total_duration(tmp_path: Path, wav_factory):
    clip1 = wav_factory(tmp_path / "raw" / "clip1.wav", duration_sec=2.5, sample_rate=22050)
    clip2 = wav_factory(tmp_path / "raw" / "clip2.wav", duration_sec=2.5, sample_rate=22050)
    out_dir = tmp_path / "dataset"

    asr = _FakeASR()
    builder = DatasetBuilder(asr_model=asr)

    # First run processes clip1
    res1 = builder.build([clip1], out_dir, language="en", speaker_name="hero", eval_percentage=0.5)
    assert res1.processed_files == 1
    assert res1.skipped_files == 0
    assert res1.total_segments == 2
    assert res1.total_audio_seconds == pytest.approx(2.5, abs=0.05)
    assert res1.train_csv.is_file()
    assert res1.eval_csv.is_file()
    assert (out_dir / "lang.txt").read_text(encoding="utf-8").strip() == "en"

    # Second run passes both clip1 (must be skipped, duration still counted!) and clip2
    res2 = builder.build([clip1, clip2], out_dir, language="en", speaker_name="hero", eval_percentage=0.25)
    assert res2.skipped_files == 1
    assert res2.processed_files == 1
    assert res2.total_segments == 4
    assert res2.total_audio_seconds == pytest.approx(5.0, abs=0.1)
    assert len(asr.calls) == 2  # clip1 once, clip2 once

    with open(res2.train_csv, "r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f, delimiter="|"))
    with open(res2.eval_csv, "r", encoding="utf-8") as f:
        eval_rows = list(csv.DictReader(f, delimiter="|"))
    assert len(train_rows) + len(eval_rows) == 4


def test_find_latest_checkpoint(tmp_path: Path):
    run_dir = tmp_path / "run" / "training" / "GPT_XTTS_FT-01"
    run_dir.mkdir(parents=True)
    (run_dir / "checkpoint_500.pth").write_bytes(b"a")
    (run_dir / "checkpoint_1500.pth").write_bytes(b"b")
    (run_dir / "checkpoint_1000.pth").write_bytes(b"c")

    latest = find_latest_checkpoint(tmp_path / "run" / "training")
    assert latest is not None
    assert latest.name == "checkpoint_1500.pth"


def test_export_model_strips_optimizer_dvae_fp16_and_writes_manifest(tmp_path: Path):
    src_ckpt = tmp_path / "best_model.pth"
    raw_checkpoint = {
        "optimizer": {"state": [1, 2, 3] * 100},
        "scaler": {"scale": 65536.0},
        "model": {
            "gpt.weight": np.ones((16, 16), dtype=np.float32),
            "dvae.encoder.weight": np.ones((64, 64), dtype=np.float32),
            "xtts.dvae.decoder.bias": np.zeros((32,), dtype=np.float32),
            "hifigan.conv": np.ones((8,), dtype=np.float32),
        },
        "step": 1200,
    }
    src_ckpt.write_bytes(pickle.dumps(raw_checkpoint))

    cfg_src = tmp_path / "config.json"
    cfg_src.write_text('{"model": "xtts"}', encoding="utf-8")

    out_dir = tmp_path / "exported" / "my_ft_v1"
    res = export_model(
        src_ckpt,
        out_dir,
        model_id="my_ft_v1",
        base_version="v2.0.2",
        language="ru",
        fp16=True,
        copy_assets={"config.json": cfg_src},
        loader=lambda p: pickle.loads(p.read_bytes()),
        saver=lambda obj, p: p.write_bytes(pickle.dumps(obj)),
    )

    assert res.model_path.is_file()
    assert res.manifest_path.is_file()
    assert not (out_dir / "model.pth.part").exists()
    assert res.dtype == "fp16"
    assert res.exported_size_bytes < res.original_size_bytes
    assert "optimizer" in res.stripped_keys
    assert "scaler" in res.stripped_keys
    assert "model.dvae.encoder.weight" in res.stripped_keys
    assert "model.xtts.dvae.decoder.bias" in res.stripped_keys

    loaded = pickle.loads(res.model_path.read_bytes())
    assert "optimizer" not in loaded
    assert "scaler" not in loaded
    assert "dvae.encoder.weight" not in loaded["model"]
    assert loaded["model"]["gpt.weight"].dtype == np.float16
    assert loaded["model"]["hifigan.conv"].dtype == np.float16

    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["model_id"] == "my_ft_v1"
    assert manifest["language"] == "ru"
    assert manifest["dtype"] == "fp16"
    assert "config.json" in manifest["files"]
    assert "model.pth" in manifest["files"]
