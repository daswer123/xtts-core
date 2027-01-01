"""Voice sample validation, path-safe speaker registry, and thread-safe VoiceCache."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Sequence
import wave

from xtts_core.compat import safe_torch_load

VOICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
MIN_XTTS_SAMPLE_SECONDS = 0.33
MAX_UPLOAD_SAMPLE_BYTES = 50 * 1024 * 1024  # 50 MB


class InvalidVoiceSampleError(ValueError):
    """Raised when a speaker voice sample is invalid or unusable by XTTS."""


def normalize_voice_id(value: str) -> str:
    """Validate and normalize a speaker identifier (rejects path separators and traversal)."""
    voice_id = str(value or "").strip()
    if voice_id.lower().endswith(".wav"):
        voice_id = voice_id[:-4]
    if (
        not voice_id
        or "/" in voice_id
        or "\\" in voice_id
        or ".." in voice_id
        or not VOICE_ID_PATTERN.fullmatch(voice_id)
    ):
        raise ValueError(
            "Voice ID must start with an alphanumeric character and use only "
            "letters, numbers, dot, dash, or underscore."
        )
    return voice_id


def resolve_safe_path(base_dir: str | Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` strictly inside ``base_dir``, preventing path traversal."""
    raw = str(relative_path or "").strip()
    if not raw or "\x00" in raw:
        raise ValueError("Invalid file path.")

    normalized_rel = Path(raw.replace("\\", "/"))
    if normalized_rel.is_absolute() or ".." in normalized_rel.parts:
        raise ValueError("Path traversal is not allowed.")

    base = Path(base_dir).resolve()
    candidate = (base / normalized_rel).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("Path escapes base directory.") from exc
    return candidate


def _wav_duration_from_stream(stream: io.BytesIO | str | Path) -> float:
    with wave.open(stream if isinstance(stream, io.BytesIO) else str(stream), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_rate = wav_file.getframerate()
        nframes = wav_file.getnframes()
        if channels <= 0 or sample_rate <= 0:
            raise InvalidVoiceSampleError("WAV has invalid audio stream parameters.")
        return nframes / float(sample_rate)


def validate_wav_bytes(
    content: bytes,
    *,
    min_duration_seconds: float = MIN_XTTS_SAMPLE_SECONDS,
    max_bytes: int = MAX_UPLOAD_SAMPLE_BYTES,
) -> float:
    """Validate raw WAV bytes (RIFF/WAVE header, parseable stream, duration >= min)."""
    if not content:
        raise InvalidVoiceSampleError("WAV payload is empty.")
    if len(content) > max_bytes:
        raise InvalidVoiceSampleError(
            f"WAV exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    if len(content) < 12 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
        raise InvalidVoiceSampleError("File is not a valid RIFF/WAVE audio file.")

    try:
        duration = _wav_duration_from_stream(io.BytesIO(content))
    except InvalidVoiceSampleError:
        raise
    except wave.Error as exc:
        raise InvalidVoiceSampleError(f"WAV could not be parsed: {exc}") from exc

    if not math.isfinite(duration) or duration <= 0:
        raise InvalidVoiceSampleError("WAV has empty or invalid duration.")
    if duration < min_duration_seconds:
        raise InvalidVoiceSampleError(
            f"WAV duration {duration:.3f}s is shorter than the XTTS minimum of {min_duration_seconds:.3f}s."
        )
    return duration


def get_wav_duration_seconds(path: str | Path) -> float:
    """Validate RIFF/WAVE header and return duration in seconds for a WAV file on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise InvalidVoiceSampleError(f"Voice file does not exist: {file_path}")
    with open(file_path, "rb") as handle:
        header = handle.read(12)
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise InvalidVoiceSampleError(f"{file_path.name} is not a valid RIFF/WAVE file.")

    try:
        return _wav_duration_from_stream(file_path)
    except wave.Error:
        # Fallback for IEEE float / extensible WAV containers supported by soundfile
        try:
            import soundfile as sf

            info = sf.info(str(file_path))
            if info.samplerate <= 0:
                raise InvalidVoiceSampleError(f"{file_path.name} has invalid sample rate.")
            return info.frames / float(info.samplerate)
        except InvalidVoiceSampleError:
            raise
        except Exception as exc:
            raise InvalidVoiceSampleError(f"Unreadable WAV {file_path.name}: {exc}") from exc


def validate_wav_file(
    path: str | Path,
    *,
    min_duration_seconds: float = MIN_XTTS_SAMPLE_SECONDS,
) -> float:
    """Validate a WAV file on disk and return its duration in seconds."""
    duration = get_wav_duration_seconds(path)
    if not math.isfinite(duration) or duration <= 0:
        raise InvalidVoiceSampleError(f"{Path(path).name} has empty or invalid duration.")
    if duration < min_duration_seconds:
        raise InvalidVoiceSampleError(
            f"{Path(path).name} duration {duration:.3f}s is shorter than the XTTS minimum "
            f"of {min_duration_seconds:.3f}s."
        )
    return duration


def filter_valid_voice_samples(
    sample_paths: Sequence[str | Path],
    *,
    min_duration_seconds: float = MIN_XTTS_SAMPLE_SECONDS,
    get_duration_seconds: Callable[[Path], float] | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Filter speaker WAV paths into ``(valid_paths, rejected_with_reasons)``."""
    duration_fn = get_duration_seconds or get_wav_duration_seconds
    valid_paths: list[Path] = []
    rejected_paths: list[tuple[Path, str]] = []

    for raw_path in sample_paths:
        path = Path(raw_path)
        try:
            duration = float(duration_fn(path))
        except Exception as exc:
            rejected_paths.append((path, f"unreadable WAV ({type(exc).__name__}: {exc})"))
            continue

        if not math.isfinite(duration) or duration <= 0:
            rejected_paths.append((path, "empty or invalid WAV duration"))
        elif duration < min_duration_seconds:
            rejected_paths.append(
                (
                    path,
                    f"duration {duration:.3f}s is shorter than the XTTS minimum "
                    f"of {min_duration_seconds:.3f}s",
                )
            )
        else:
            valid_paths.append(path)

    return valid_paths, rejected_paths


class VoiceRegistry:
    """Path-safe speaker registry supporting flat ``<id>.wav`` and multi-sample ``<id>/*.wav``."""

    def __init__(
        self,
        speakers_dir: str | Path,
        *,
        min_duration_seconds: float = MIN_XTTS_SAMPLE_SECONDS,
    ) -> None:
        self.speakers_dir = Path(speakers_dir)
        self.min_duration_seconds = min_duration_seconds

    def list_voices(self) -> list[str]:
        if not self.speakers_dir.is_dir():
            return []
        voices: set[str] = set()
        for entry in self.speakers_dir.iterdir():
            if entry.is_file() and entry.suffix.lower() == ".wav":
                voices.add(entry.stem)
            elif entry.is_dir():
                if any(p.is_file() and p.suffix.lower() == ".wav" for p in entry.iterdir()):
                    voices.add(entry.name)
        return sorted(voices)

    def flat_voice_path(self, voice_id: str) -> Path:
        normalized = normalize_voice_id(voice_id)
        return resolve_safe_path(self.speakers_dir, f"{normalized}.wav")

    def save_voice_bytes(
        self,
        voice_id: str,
        content: bytes,
        *,
        overwrite: bool = True,
    ) -> Path:
        validate_wav_bytes(content, min_duration_seconds=self.min_duration_seconds)
        self.speakers_dir.mkdir(parents=True, exist_ok=True)
        dest = self.flat_voice_path(voice_id)
        if dest.exists() and not overwrite:
            raise FileExistsError(f"Voice {voice_id!r} already exists.")
        part = dest.with_name(f"{dest.name}.part")
        try:
            part.write_bytes(content)
            os.replace(part, dest)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return dest

    def delete_voice(self, voice_id: str) -> Path | None:
        path = self.flat_voice_path(voice_id)
        if not path.is_file():
            return None
        path.unlink()
        return path

    def resolve_voice(
        self,
        speaker: str | Path | Sequence[str | Path],
        *,
        validate: bool = True,
    ) -> list[Path]:
        """Resolve a voice ID, explicit WAV path, or list of WAV paths into validated files."""
        if isinstance(speaker, (list, tuple)):
            raw_paths = [Path(p) for p in speaker]
            if not raw_paths:
                raise InvalidVoiceSampleError("Speaker sample list is empty.")
        else:
            raw_paths = self._resolve_single(speaker)

        if not validate:
            return sorted(raw_paths)

        valid, rejected = filter_valid_voice_samples(
            raw_paths, min_duration_seconds=self.min_duration_seconds
        )
        if not valid:
            details = "; ".join(f"{p.name}: {reason}" for p, reason in rejected)
            raise InvalidVoiceSampleError(f"No valid WAV voice samples found ({details}).")
        return sorted(valid)

    def _resolve_single(self, speaker: str | Path) -> list[Path]:
        if isinstance(speaker, Path):
            if speaker.is_absolute():
                if speaker.is_dir():
                    wavs = sorted(p for p in speaker.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
                    if not wavs:
                        raise InvalidVoiceSampleError(f"No WAV files found in {speaker}")
                    return wavs
                if speaker.is_file():
                    return [speaker]
                raise FileNotFoundError(f"Voice file not found: {speaker}")
            speaker_str = str(speaker)
        else:
            speaker_str = str(speaker or "").strip()
            if not speaker_str:
                raise ValueError("Speaker name or path cannot be empty.")
            p = Path(speaker_str)
            if p.is_absolute():
                return self._resolve_single(p)

        # Relative reference: must stay strictly inside speakers_dir
        if speaker_str.lower().endswith(".wav"):
            candidate = resolve_safe_path(self.speakers_dir, speaker_str)
            if not candidate.is_file():
                raise FileNotFoundError(f"Voice file not found: {speaker_str}")
            return [candidate]

        voice_id = normalize_voice_id(speaker_str)
        folder = resolve_safe_path(self.speakers_dir, voice_id)
        flat_file = resolve_safe_path(self.speakers_dir, f"{voice_id}.wav")

        if folder.is_dir():
            wavs = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
            if not wavs:
                raise InvalidVoiceSampleError(f"No WAV files found in speaker folder {folder}")
            return wavs
        if flat_file.is_file():
            return [flat_file]
        raise FileNotFoundError(f"Voice {voice_id!r} not found in {self.speakers_dir}")


class VoiceCache:
    """Thread-safe RAM LRU cache with optional ``.pt`` disk persistence for speaker latents.

    Cache keys incorporate ``(model_id, [(resolved_path, mtime_ns, size), ...])``, so
    editing a WAV file or switching models automatically invalidates stale latents.
    """

    def __init__(
        self,
        max_size: int = 64,
        *,
        disk_dir: str | Path | None = None,
        serializer: Callable[[Any, Path], None] | None = None,
        deserializer: Callable[[Path], Any] | None = None,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self.max_size = max_size
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._serializer = serializer
        self._deserializer = deserializer
        self._lock = threading.RLock()
        self._ram: OrderedDict[str, tuple[str, Any]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(model_id: str, wav_paths: Sequence[str | Path]) -> str:
        """Compute a deterministic cache key from model ID and WAV file fingerprints."""
        fingerprints: list[str] = []
        for raw_path in sorted((Path(p).resolve() for p in wav_paths), key=str):
            st = raw_path.stat()
            fingerprints.append(f"{raw_path}|{st.st_mtime_ns}|{st.st_size}")
        payload = f"{model_id}\n" + "\n".join(fingerprints)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _disk_path(self, key: str) -> Path | None:
        if self.disk_dir is None:
            return None
        return self.disk_dir / f"{key}.pt"

    def _save_to_disk(self, key: str, value: Any) -> None:
        path = self._disk_path(key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.name}.part")
        try:
            if self._serializer is not None:
                self._serializer(value, part)
            else:
                import torch

                torch.save(value, part)
            os.replace(part, path)
        except BaseException:
            part.unlink(missing_ok=True)
            raise

    def _load_from_disk(self, key: str) -> tuple[bool, Any]:
        path = self._disk_path(key)
        if path is None or not path.is_file():
            return False, None
        try:
            if self._deserializer is not None:
                return True, self._deserializer(path)
            return True, safe_torch_load(path, map_location="cpu")
        except Exception:
            return False, None

    def get(self, model_id: str, wav_paths: Sequence[str | Path]) -> Any | None:
        key = self.make_key(model_id, wav_paths)
        with self._lock:
            entry = self._ram.get(key)
            if entry is not None:
                self._ram.move_to_end(key)
                self._hits += 1
                return entry[1]

            found, value = self._load_from_disk(key)
            if found:
                self._put_ram(key, model_id, value)
                self._hits += 1
                return value

            self._misses += 1
            return None

    def _put_ram(self, key: str, model_id: str, value: Any) -> None:
        self._ram[key] = (model_id, value)
        self._ram.move_to_end(key)
        while len(self._ram) > self.max_size:
            self._ram.popitem(last=False)

    def set(self, model_id: str, wav_paths: Sequence[str | Path], value: Any) -> str:
        key = self.make_key(model_id, wav_paths)
        with self._lock:
            self._put_ram(key, model_id, value)
            if self.disk_dir is not None:
                self._save_to_disk(key, value)
        return key

    def get_or_compute(
        self,
        model_id: str,
        wav_paths: Sequence[str | Path],
        compute_fn: Callable[[], Any],
    ) -> Any:
        cached = self.get(model_id, wav_paths)
        if cached is not None:
            return cached
        value = compute_fn()
        self.set(model_id, wav_paths, value)
        return value

    def invalidate(self, model_id: str | None = None) -> int:
        """Drop cached RAM entries (all, or only for ``model_id``). Returns removed count."""
        with self._lock:
            if model_id is None:
                count = len(self._ram)
                self._ram.clear()
                return count
            keys = [k for k, (mid, _) in self._ram.items() if mid == model_id]
            for k in keys:
                del self._ram[k]
            return len(keys)

    def clear(self, *, include_disk: bool = False) -> None:
        with self._lock:
            self._ram.clear()
            if include_disk and self.disk_dir is not None and self.disk_dir.is_dir():
                for pt_file in self.disk_dir.glob("*.pt"):
                    pt_file.unlink(missing_ok=True)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._ram),
                "max_size": self.max_size,
                "hits": self._hits,
                "misses": self._misses,
            }
