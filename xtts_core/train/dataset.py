"""Whisper-powered XTTS dataset builder with compute_type fallback and idempotent skip."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
import random
from typing import Any, Callable, Iterable, Sequence
import wave

from loguru import logger
import numpy as np

from xtts_core.text import clean_text, normalize_language

AUDIO_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus")

DatasetProgressCallback = Callable[[int, int, str], None]


class TrainDependencyError(ImportError):
    """Raised when optional ``[train]`` dependencies are missing."""


@dataclass(slots=True)
class DatasetBuildResult:
    """Summary returned by :meth:`DatasetBuilder.build`."""

    train_csv: Path
    eval_csv: Path
    lang_file: Path
    total_audio_seconds: float
    processed_files: int
    skipped_files: int
    total_segments: int


def list_audio_files(base_dir: str | Path, *, contains: str | None = None) -> list[Path]:
    """Recursively collect supported audio files sorted deterministically."""
    root = Path(base_dir)
    found: list[Path] = []
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if contains is not None and contains not in name:
                continue
            if Path(name).suffix.lower() in AUDIO_EXTENSIONS:
                found.append(Path(dirpath) / name)
    return found


def _default_duration_seconds(audio_path: Path) -> float:
    """Best-effort audio duration lookup without decoding the full waveform when possible."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wav_file:
                sr = wav_file.getframerate()
                if sr > 0:
                    return wav_file.getnframes() / float(sr)
        except Exception:
            pass

    try:
        import soundfile as sf

        info = sf.info(str(audio_path))
        if info.samplerate > 0:
            return info.frames / float(info.samplerate)
    except Exception:
        pass

    try:
        import torchaudio

        info = torchaudio.info(str(audio_path))
        if info.sample_rate > 0:
            return info.num_frames / float(info.sample_rate)
    except Exception:
        pass

    return 0.0


def _default_load_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio as 1-D float32 mono waveform and sample rate."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        return arr.reshape(-1), int(sr)
    except Exception:
        pass

    try:
        import torchaudio

        wav, sr = torchaudio.load(str(audio_path))
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        return wav.squeeze(0).detach().cpu().float().numpy(), int(sr)
    except Exception as exc:
        raise RuntimeError(f"Unable to load audio file {audio_path}: {exc}") from exc


def _default_save_audio(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm)


def _read_metadata_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="|")
        for row in reader:
            if row.get("audio_file"):
                rows.append(
                    {
                        "audio_file": str(row["audio_file"]),
                        "text": str(row.get("text", "")),
                        "speaker_name": str(row.get("speaker_name", "coqui")),
                    }
                )
    return rows


def _write_metadata_csv(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    sorted_rows = sorted(rows, key=lambda r: r["audio_file"])
    try:
        with open(part, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["audio_file", "text", "speaker_name"],
                delimiter="|",
            )
            writer.writeheader()
            writer.writerows(sorted_rows)
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _clean_segment_text(text: str, language: str) -> str:
    """Apply Coqui multilingual_cleaners if available, otherwise fall back to clean_text."""
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        from TTS.tts.layers.xtts.tokenizer import multilingual_cleaners

        return str(multilingual_cleaners(stripped, language)).strip()
    except Exception:
        return clean_text(stripped)


def create_whisper_model(
    model_name: str = "large-v3",
    *,
    device: str = "auto",
    compute_type: str = "auto",
    whisper_cls: Any | None = None,
) -> Any:
    """Instantiate a ``faster_whisper.WhisperModel`` with automatic compute_type fallback."""
    if whisper_cls is None:
        try:
            from faster_whisper import WhisperModel as whisper_cls  # type: ignore[assignment]
        except ImportError as exc:
            raise TrainDependencyError(
                "Dataset building requires faster-whisper: pip install 'xtts-core[train]'."
            ) from exc

    resolved_device = device
    if resolved_device == "auto":
        try:
            import torch

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            resolved_device = "cpu"

    if compute_type != "auto":
        candidates = [compute_type, "float32"] if compute_type != "float32" else ["float32"]
    elif resolved_device == "cuda":
        candidates = ["float16", "int8_float16", "int8", "float32"]
    else:
        candidates = ["int8", "float32"]

    last_error: Exception | None = None
    for ct in candidates:
        try:
            model = whisper_cls(model_name, device=resolved_device, compute_type=ct)
            logger.info(
                f"[xtts-core.train] Loaded WhisperModel({model_name!r}, device={resolved_device!r}, compute_type={ct!r})"
            )
            return model
        except Exception as exc:
            logger.warning(
                f"[xtts-core.train] Whisper compute_type={ct!r} failed on {resolved_device!r} ({exc}); trying fallback."
            )
            last_error = exc

    raise RuntimeError(
        f"Failed to initialize WhisperModel({model_name!r}) on {resolved_device!r} "
        f"with compute types {candidates}: {last_error}"
    ) from last_error


class DatasetBuilder:
    """Builds XTTS ``metadata_train.csv`` / ``metadata_eval.csv`` datasets from raw audio files."""

    def __init__(
        self,
        *,
        whisper_model: str = "large-v3",
        device: str = "auto",
        compute_type: str = "auto",
        asr_model: Any | None = None,
        audio_loader: Callable[[Path], tuple[np.ndarray, int]] | None = None,
        audio_saver: Callable[[Path, np.ndarray, int], None] | None = None,
        duration_fn: Callable[[Path], float] | None = None,
    ) -> None:
        self.whisper_model_name = whisper_model
        self.device = device
        self.compute_type = compute_type
        self._asr_model = asr_model
        self._load_audio = audio_loader or _default_load_audio
        self._save_audio = audio_saver or _default_save_audio
        self._duration_fn = duration_fn or _default_duration_seconds

    def _get_asr_model(self) -> Any:
        if self._asr_model is None:
            self._asr_model = create_whisper_model(
                self.whisper_model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._asr_model

    def build(
        self,
        audio_files: Iterable[str | Path],
        output_dir: str | Path,
        *,
        language: str = "en",
        speaker_name: str = "coqui",
        buffer: float = 0.2,
        eval_percentage: float = 0.15,
        min_segment_seconds: float = 0.33,
        seed: int | None = 42,
        progress_callback: DatasetProgressCallback | None = None,
    ) -> DatasetBuildResult:
        """Transcribe and slice ``audio_files`` into XTTS training/eval CSVs.

        Files whose stem already appears under ``wavs/<stem>_`` in existing metadata are
        skipped idempotently while still contributing their duration to ``total_audio_seconds``.
        """
        lang = normalize_language(language)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        lang_file = out_path / "lang.txt"
        existing_lang = lang_file.read_text(encoding="utf-8").strip() if lang_file.is_file() else None
        if existing_lang != lang:
            lang_file.write_text(f"{lang}\n", encoding="utf-8")

        train_csv = out_path / "metadata_train.csv"
        eval_csv = out_path / "metadata_eval.csv"

        existing_rows = _read_metadata_csv(train_csv) + _read_metadata_csv(eval_csv)
        existing_audio_keys = [row["audio_file"] for row in existing_rows]

        files_list = [
            Path(item) if isinstance(item, (str, os.PathLike)) else Path(getattr(item, "name", item))
            for item in audio_files
        ]
        total_files = len(files_list)
        total_audio_seconds = 0.0
        processed_files = 0
        skipped_files = 0
        new_rows: list[dict[str, str]] = []

        asr_model = None
        sentence_terminators = ("!", "。", ".", "?")

        for idx, audio_path in enumerate(files_list, start=1):
            stem = audio_path.stem
            prefix = f"wavs/{stem}_"
            already_done = any(key.startswith(prefix) for key in existing_audio_keys)

            if already_done:
                skipped_files += 1
                total_audio_seconds += float(self._duration_fn(audio_path))
                if progress_callback is not None:
                    progress_callback(idx, total_files, f"Skipped {audio_path.name} (already processed)")
                continue

            if asr_model is None:
                asr_model = self._get_asr_model()

            wav, sr = self._load_audio(audio_path)
            if sr <= 0 or len(wav) == 0:
                continue
            total_audio_seconds += len(wav) / float(sr)
            processed_files += 1

            segments, _ = asr_model.transcribe(
                str(audio_path),
                vad_filter=True,
                word_timestamps=True,
                language=lang,
            )
            words_list: list[Any] = []
            for segment in segments:
                words = getattr(segment, "words", None)
                if words:
                    words_list.extend(list(words))

            seg_idx = 0
            sentence = ""
            sentence_start = 0.0
            first_word = True

            for word_idx, word in enumerate(words_list):
                word_text = str(getattr(word, "word", ""))
                word_start = float(getattr(word, "start", 0.0))
                word_end_ts = float(getattr(word, "end", word_start))

                if first_word:
                    if word_idx == 0:
                        sentence_start = max(word_start - buffer, 0.0)
                    else:
                        prev_end = float(getattr(words_list[word_idx - 1], "end", word_start))
                        sentence_start = max(word_start - buffer, (prev_end + word_start) / 2.0)
                    sentence = word_text
                    first_word = False
                else:
                    sentence += word_text

                is_last = word_idx == len(words_list) - 1
                ends_sentence = bool(word_text) and word_text[-1] in sentence_terminators

                if ends_sentence or is_last:
                    cleaned = _clean_segment_text(sentence, lang)
                    first_word = True
                    sentence = ""
                    if not cleaned:
                        continue

                    if word_idx + 1 < len(words_list):
                        next_start = float(getattr(words_list[word_idx + 1], "start", word_end_ts))
                    else:
                        next_start = max(0.0, (len(wav) - 1) / float(sr))

                    slice_end = min((word_end_ts + next_start) / 2.0, word_end_ts + buffer)
                    start_frame = max(0, int(sr * sentence_start))
                    end_frame = min(len(wav), int(sr * slice_end))
                    clip = wav[start_frame:end_frame]

                    if len(clip) < int(sr * min_segment_seconds):
                        continue

                    rel_wav = f"wavs/{stem}_{seg_idx:08d}.wav"
                    seg_idx += 1
                    self._save_audio(out_path / rel_wav, clip, sr)
                    new_rows.append(
                        {
                            "audio_file": rel_wav,
                            "text": cleaned,
                            "speaker_name": speaker_name,
                        }
                    )

            if progress_callback is not None:
                progress_callback(idx, total_files, f"Processed {audio_path.name}")

        # Deduplicate while preserving latest entries
        merged_by_key: dict[str, dict[str, str]] = {}
        for row in existing_rows + new_rows:
            merged_by_key[row["audio_file"]] = row
        combined = list(merged_by_key.values())

        if combined:
            rng = random.Random(seed)
            shuffled = list(combined)
            rng.shuffle(shuffled)

            num_eval = int(len(shuffled) * eval_percentage)
            if len(shuffled) > 1 and num_eval == 0 and eval_percentage > 0:
                num_eval = 1

            eval_rows = shuffled[:num_eval]
            train_rows = shuffled[num_eval:]

            _write_metadata_csv(train_csv, train_rows)
            _write_metadata_csv(eval_csv, eval_rows)

        return DatasetBuildResult(
            train_csv=train_csv,
            eval_csv=eval_csv,
            lang_file=lang_file,
            total_audio_seconds=total_audio_seconds,
            processed_files=processed_files,
            skipped_files=skipped_files,
            total_segments=len(combined),
        )
