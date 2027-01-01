"""XTTS v2 GPT fine-tuner with checkpoint resume, VRAM profiles, and progress callbacks."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable

from xtts_core.compat import patch_torch_load, patch_torchaudio_load
from xtts_core.config import TrainConfig
from xtts_core.models import ModelStore
from xtts_core.train.dataset import TrainDependencyError

_CHECKPOINT_STEP_RE = re.compile(r"checkpoint_(\d+)\.pth$")


@dataclass(slots=True)
class TrainProgressEvent:
    """Structured training event suitable for SSE streams, WebUI progress bars, or CLI."""

    stage: str
    message: str
    epoch: int = 0
    total_epochs: int = 0
    step: int = 0
    loss: float | None = None
    checkpoint_path: Path | None = None


@dataclass(slots=True)
class TrainResult:
    """Artifacts produced by a completed :class:`GPTFineTuner` run."""

    output_dir: Path
    training_run_dir: Path
    best_model_path: Path
    config_path: Path
    vocab_path: Path
    speakers_path: Path
    reference_wav: Path | None
    resumed_from: Path | None = None


ProgressCallback = Callable[[TrainProgressEvent], None]


def find_latest_checkpoint(training_dir: str | Path) -> Path | None:
    """Locate the most recent ``checkpoint_*.pth`` under ``training_dir`` for resume."""
    root = Path(training_dir)
    if not root.is_dir():
        return None
    candidates = [p for p in root.rglob("checkpoint_*.pth") if p.is_file()]
    if not candidates:
        return None

    def _sort_key(path: Path) -> tuple[int, float]:
        match = _CHECKPOINT_STEP_RE.search(path.name)
        step = int(match.group(1)) if match else -1
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (step, mtime)

    return max(candidates, key=_sort_key)


def find_latest_best_model(training_dir: str | Path) -> Path | None:
    """Locate the most recent ``best_model.pth`` under ``training_dir``."""
    root = Path(training_dir)
    if not root.is_dir():
        return None
    candidates = [p for p in root.rglob("best_model.pth") if p.is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class GPTFineTuner:
    """Runs XTTS v2 GPT fine-tuning with automatic resume and progress callbacks."""

    def __init__(
        self,
        config: TrainConfig,
        *,
        model_store: ModelStore | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self.config = config
        self.model_store = model_store or ModelStore(
            config.output_dir / "models",
            base_models_dir=config.base_models_dir,
        )
        self.progress_callback = progress_callback

    def _emit(
        self,
        stage: str,
        message: str,
        *,
        epoch: int = 0,
        step: int = 0,
        loss: float | None = None,
        checkpoint_path: Path | None = None,
    ) -> None:
        if self.progress_callback is not None:
            self.progress_callback(
                TrainProgressEvent(
                    stage=stage,
                    message=message,
                    epoch=epoch,
                    total_epochs=self.config.num_epochs,
                    step=step,
                    loss=loss,
                    checkpoint_path=checkpoint_path,
                )
            )

    def _build_trainer_callbacks(self) -> dict[str, Callable[..., None]]:
        def _on_epoch_end(trainer: Any) -> None:
            epoch = int(getattr(trainer, "epochs_done", 0))
            step = int(getattr(trainer, "total_steps_done", 0))
            self._emit(
                "epoch_end",
                f"Finished epoch {epoch}/{self.config.num_epochs} (step {step})",
                epoch=epoch,
                step=step,
            )

        def _on_train_step_end(trainer: Any) -> None:
            step = int(getattr(trainer, "total_steps_done", 0))
            if step % 25 != 0:
                return
            epoch = int(getattr(trainer, "epochs_done", 0))
            keep_avg = getattr(trainer, "keep_avg_train", None)
            loss_val = None
            if keep_avg is not None and hasattr(keep_avg, "avg_values"):
                raw = keep_avg.avg_values.get("avg_loss")
                if raw is not None:
                    loss_val = float(raw)
            self._emit(
                "train_step",
                f"Epoch {epoch}/{self.config.num_epochs}, step {step}",
                epoch=epoch,
                step=step,
                loss=loss_val,
            )

        return {
            "on_epoch_end": _on_epoch_end,
            "on_train_step_end": _on_train_step_end,
        }

    def train(self, train_csv: str | Path, eval_csv: str | Path) -> TrainResult:
        """Execute GPT fine-tuning using ``metadata_train.csv`` and ``metadata_eval.csv``."""
        try:
            from trainer import Trainer, TrainerArgs
            from TTS.config.shared_configs import BaseDatasetConfig
            from TTS.tts.datasets import load_tts_samples
            from TTS.tts.layers.xtts.trainer.gpt_trainer import (
                GPTArgs,
                GPTTrainer,
                GPTTrainerConfig,
                XttsAudioConfig,
            )
        except ImportError as exc:
            raise TrainDependencyError(
                "Fine-tuning requires Coqui Trainer and coqui-tts: pip install 'xtts-core[train]'."
            ) from exc

        patch_torch_load()
        patch_torchaudio_load()

        train_csv_path = Path(train_csv)
        eval_csv_path = Path(eval_csv)
        if not train_csv_path.is_file():
            raise FileNotFoundError(f"Training metadata CSV not found: {train_csv_path}")
        if not eval_csv_path.is_file():
            raise FileNotFoundError(f"Evaluation metadata CSV not found: {eval_csv_path}")

        self._emit("prepare", f"Ensuring base XTTS {self.config.base_version} assets...")
        base_files = self.model_store.ensure_base_models(self.config.base_version, include_dvae=True)

        ready_dir = self.config.output_dir / "ready"
        ready_dir.mkdir(parents=True, exist_ok=True)
        run_training_dir = self.config.output_dir / "run" / "training"
        run_training_dir.mkdir(parents=True, exist_ok=True)

        vocab_path = ready_dir / "vocab.json"
        config_path = ready_dir / "config.json"
        speakers_path = ready_dir / "speakers_xtts.pth"
        shutil.copy2(base_files["vocab.json"], vocab_path)
        shutil.copy2(base_files["config.json"], config_path)
        shutil.copy2(base_files["speakers_xtts.pth"], speakers_path)

        xtts_checkpoint = base_files["model.pth"]
        if self.config.custom_model_path is not None:
            custom_path = Path(self.config.custom_model_path)
            if not custom_path.is_file():
                raise FileNotFoundError(f"Custom model checkpoint not found: {custom_path}")
            xtts_checkpoint = custom_path

        restore_path: Path | None = None
        if self.config.resume:
            restore_path = find_latest_checkpoint(run_training_dir)
            if restore_path is not None:
                self._emit(
                    "resume",
                    f"Resuming training from {restore_path.name}",
                    checkpoint_path=restore_path,
                )

        dataset_cfg = BaseDatasetConfig(
            formatter="coqui",
            dataset_name="ft_dataset",
            path=str(train_csv_path.parent),
            meta_file_train=str(train_csv_path),
            meta_file_val=str(eval_csv_path),
            language=self.config.language,
        )

        num_workers = 0 if self.config.language == "ja" else min(8, os.cpu_count() or 1)
        model_args = GPTArgs(
            max_conditioning_length=132300,
            min_conditioning_length=66150,
            debug_loading_failures=False,
            max_wav_length=self.config.max_audio_length_frames,
            max_text_length=200,
            mel_norm_file=str(base_files["mel_stats.pth"]),
            dvae_checkpoint=str(base_files["dvae.pth"]),
            xtts_checkpoint=str(xtts_checkpoint),
            tokenizer_file=str(vocab_path),
            gpt_num_audio_tokens=1026,
            gpt_start_audio_token=1024,
            gpt_stop_audio_token=1025,
            gpt_use_masking_gt_prompt_approach=True,
            gpt_use_perceiver_resampler=True,
        )
        audio_config = XttsAudioConfig(
            sample_rate=22050,
            dvae_sample_rate=22050,
            output_sample_rate=24000,
        )
        trainer_cfg = GPTTrainerConfig(
            epochs=self.config.num_epochs,
            output_path=str(run_training_dir),
            model_args=model_args,
            run_name="GPT_XTTS_FT",
            project_name="XTTS_trainer",
            run_description="GPT XTTS fine-tuning (xtts-core)",
            dashboard_logger="tensorboard",
            logger_uri=None,
            audio=audio_config,
            batch_size=self.config.batch_size,
            batch_group_size=48,
            eval_batch_size=self.config.batch_size,
            num_loader_workers=num_workers,
            eval_split_max_size=256,
            print_step=50,
            plot_step=100,
            log_model_step=100,
            save_step=self.config.save_step,
            save_n_checkpoints=self.config.save_n_checkpoints,
            save_checkpoints=True,
            print_eval=False,
            optimizer="AdamW",
            optimizer_wd_only_on_weights=True,
            optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
            lr=self.config.learning_rate,
            lr_scheduler="MultiStepLR",
            lr_scheduler_params={
                "milestones": [50000 * 18, 150000 * 18, 300000 * 18],
                "gamma": 0.5,
                "last_epoch": -1,
            },
            test_sentences=[],
        )

        self._emit("load_dataset", "Loading training and evaluation samples...")
        model = GPTTrainer.init_from_config(trainer_cfg)
        train_samples, eval_samples = load_tts_samples(
            [dataset_cfg],
            eval_split=True,
            eval_split_max_size=trainer_cfg.eval_split_max_size,
            eval_split_size=trainer_cfg.eval_split_size,
        )
        if not train_samples:
            raise ValueError(
                "No usable training samples were loaded from the dataset. "
                "Check metadata_train.csv and max_audio_length_sec."
            )

        trainer = Trainer(
            TrainerArgs(
                restore_path=str(restore_path) if restore_path is not None else None,
                skip_train_epoch=False,
                start_with_eval=False,
                grad_accum_steps=self.config.grad_accum_steps,
            ),
            trainer_cfg,
            output_path=str(run_training_dir),
            model=model,
            train_samples=train_samples,
            eval_samples=eval_samples,
            callbacks=self._build_trainer_callbacks(),
        )

        self._emit("train_start", f"Starting GPT fine-tuning for {self.config.num_epochs} epochs...")
        trainer.fit()

        trainer_out = Path(trainer.output_path)
        best_model = trainer_out / "best_model.pth"
        if not best_model.is_file():
            fallback_best = find_latest_best_model(run_training_dir)
            if fallback_best is None:
                raise FileNotFoundError(f"Training completed but best_model.pth not found in {trainer_out}")
            best_model = fallback_best

        # Pick longest-text sample as default reference audio
        longest_item = max(train_samples, key=lambda item: len(str(item.get("text", "")).split()))
        ref_src = Path(longest_item["audio_file"])
        reference_wav: Path | None = None
        if ref_src.is_file():
            reference_wav = ready_dir / "reference.wav"
            shutil.copy2(ref_src, reference_wav)

        # Clean up trainer FileHandlers to avoid locked log files on Windows
        trainer_logger = logging.getLogger("trainer")
        for handler in list(trainer_logger.handlers):
            if isinstance(handler, logging.FileHandler):
                handler.close()
                trainer_logger.removeHandler(handler)

        del model, trainer, train_samples, eval_samples
        gc.collect()

        self._emit(
            "complete",
            f"Fine-tuning finished. Best checkpoint: {best_model}",
            epoch=self.config.num_epochs,
            checkpoint_path=best_model,
        )

        return TrainResult(
            output_dir=ready_dir,
            training_run_dir=trainer_out,
            best_model_path=best_model,
            config_path=config_path,
            vocab_path=vocab_path,
            speakers_path=speakers_path,
            reference_wav=reference_wav,
            resumed_from=restore_path,
        )
