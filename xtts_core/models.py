"""Model storage, atomic Hugging Face downloads, and manifest management."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Callable

from loguru import logger
from pydantic import BaseModel, Field
import requests
from tqdm import tqdm

OFFICIAL_MODEL_VERSIONS: tuple[str, ...] = ("v2.0.0", "v2.0.1", "v2.0.2", "v2.0.3", "main")
_LEGACY_VERSION_MAP: dict[str, str] = {
    "2.0.0": "v2.0.0",
    "2.0.1": "v2.0.1",
    "2.0.2": "v2.0.2",
    "2.0.3": "v2.0.3",
}

MODEL_REQUIRED_FILES: tuple[str, ...] = (
    "config.json",
    "model.pth",
    "vocab.json",
    "speakers_xtts.pth",
)
BASE_TRAINING_FILES: tuple[str, ...] = ("dvae.pth", "mel_stats.pth")
MANIFEST_FILENAME = "manifest.json"

ProgressCallback = Callable[[str, int, int], None]


class ModelManifest(BaseModel):
    """Metadata stored alongside an XTTS model checkpoint in ``manifest.json``."""

    schema_version: int = 1
    model_id: str
    base_version: str = "v2.0.2"
    language: str | None = None
    dtype: str = "fp32"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    files: dict[str, int] = Field(default_factory=dict)
    stripped_keys: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelInfo(BaseModel):
    """Summary of a local model directory inside :class:`ModelStore`."""

    name: str
    path: Path
    is_official: bool
    has_weights: bool
    has_config: bool
    has_vocab: bool
    manifest: ModelManifest | None = None

    @property
    def is_complete(self) -> bool:
        return self.has_weights and self.has_config and self.has_vocab


def normalize_model_version(version: str) -> str:
    """Normalize legacy versions like ``'2.0.2'`` to ``'v2.0.2'``."""
    raw = str(version or "").strip()
    if not raw:
        raise ValueError("Model version/name cannot be empty.")
    return _LEGACY_VERSION_MAP.get(raw, raw)


def _safe_subpath(base_dir: Path, name: str) -> Path:
    raw = str(name or "").strip()
    if not raw or "\x00" in raw or "/" in raw or "\\" in raw or raw in {".", ".."}:
        raise ValueError(f"Invalid model identifier: {name!r}")
    base = base_dir.resolve()
    candidate = (base / raw).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError(f"Model identifier escapes store directory: {name!r}") from exc
    return candidate


def atomic_download(
    url: str,
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    chunk_size: int = 65536,
    show_progress: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Atomically download ``url`` to ``destination`` via a ``.part`` temporary file.

    On failure or interruption, the partial file is removed so corrupted weights
    are never left behind.
    """
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(f"{dest.name}.part")

    client = session if session is not None else requests
    downloaded = 0

    try:
        with client.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length") or 0)
            pbar = (
                tqdm(total=total or None, unit="iB", unit_scale=True, desc=dest.name)
                if show_progress
                else None
            )
            try:
                with open(part_path, "wb") as handle:
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if pbar is not None:
                            pbar.update(len(chunk))
                        if progress_callback is not None:
                            progress_callback(dest.name, downloaded, total)
            finally:
                if pbar is not None:
                    pbar.close()

        os.replace(part_path, dest)
        return dest
    except BaseException:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


class ModelStore:
    """Manages official and fine-tuned XTTS v2 model directories and base training files."""

    def __init__(
        self,
        models_dir: str | Path,
        *,
        base_models_dir: str | Path | None = None,
        hf_repo: str = "coqui/XTTS-v2",
        hf_base_url: str = "https://huggingface.co",
        session: requests.Session | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.base_models_dir = Path(base_models_dir) if base_models_dir is not None else self.models_dir / "base_models"
        self.hf_repo = hf_repo.strip("/")
        self.hf_base_url = hf_base_url.rstrip("/")
        self._session = session

    def is_official(self, version: str) -> bool:
        return normalize_model_version(version) in OFFICIAL_MODEL_VERSIONS

    def get_model_dir(self, model_id: str) -> Path:
        normalized = normalize_model_version(model_id)
        return _safe_subpath(self.models_dir, normalized)

    def get_base_model_dir(self, version: str = "v2.0.2") -> Path:
        normalized = normalize_model_version(version)
        return _safe_subpath(self.base_models_dir, normalized)

    def model_file_urls(self, version: str) -> dict[str, str]:
        rev = normalize_model_version(version)
        base = f"{self.hf_base_url}/{self.hf_repo}"
        return {
            "config.json": f"{base}/raw/{rev}/config.json",
            "model.pth": f"{base}/resolve/{rev}/model.pth?download=true",
            "vocab.json": f"{base}/raw/{rev}/vocab.json",
            "speakers_xtts.pth": f"{base}/resolve/main/speakers_xtts.pth?download=true",
        }

    def base_training_urls(self, version: str = "v2.0.2") -> dict[str, str]:
        base = f"{self.hf_base_url}/{self.hf_repo}"
        urls = self.model_file_urls(version)
        urls["dvae.pth"] = f"{base}/resolve/main/dvae.pth?download=true"
        urls["mel_stats.pth"] = f"{base}/resolve/main/mel_stats.pth?download=true"
        return urls

    def read_manifest(self, model_id_or_dir: str | Path) -> ModelManifest | None:
        model_dir = (
            Path(model_id_or_dir)
            if isinstance(model_id_or_dir, Path) or os.path.sep in str(model_id_or_dir)
            else self.get_model_dir(str(model_id_or_dir))
        )
        manifest_path = model_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return None
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return ModelManifest.model_validate(data)

    def write_manifest(self, model_dir: str | Path, manifest: ModelManifest) -> Path:
        target_dir = Path(model_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = target_dir / MANIFEST_FILENAME
        part_path = target_dir / f"{MANIFEST_FILENAME}.part"
        payload = manifest.model_dump_json(indent=2) + "\n"
        try:
            part_path.write_text(payload, encoding="utf-8")
            os.replace(part_path, manifest_path)
        except BaseException:
            if part_path.exists():
                part_path.unlink(missing_ok=True)
            raise
        return manifest_path

    def list_models(self) -> list[ModelInfo]:
        """List all model directories present in ``models_dir`` (excluding ``base_models``)."""
        if not self.models_dir.exists():
            return []

        base_resolved = self.base_models_dir.resolve()
        results: list[ModelInfo] = []
        for entry in sorted(self.models_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if entry.resolve() == base_resolved:
                continue
            manifest = None
            try:
                manifest = self.read_manifest(entry)
            except Exception as exc:
                logger.warning(f"Failed to parse manifest in {entry}: {exc}")
            results.append(
                ModelInfo(
                    name=entry.name,
                    path=entry,
                    is_official=entry.name in OFFICIAL_MODEL_VERSIONS,
                    has_weights=(entry / "model.pth").is_file(),
                    has_config=(entry / "config.json").is_file(),
                    has_vocab=(entry / "vocab.json").is_file(),
                    manifest=manifest,
                )
            )
        return results

    def ensure_model(
        self,
        model_id: str,
        *,
        download: bool = True,
        show_progress: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> Path:
        """Ensure an official or local model exists on disk, downloading missing files if official."""
        normalized = normalize_model_version(model_id)
        model_dir = self.get_model_dir(normalized)

        if self.is_official(normalized):
            model_dir.mkdir(parents=True, exist_ok=True)
            urls = self.model_file_urls(normalized)
            downloaded_any = False
            for filename, url in urls.items():
                dest = model_dir / filename
                if dest.is_file():
                    continue
                if not download:
                    raise FileNotFoundError(
                        f"Missing required model file {dest} and auto_download is disabled."
                    )
                logger.info(f"[xtts-core] Downloading {normalized}/{filename}...")
                atomic_download(
                    url,
                    dest,
                    session=self._session,
                    show_progress=show_progress,
                    progress_callback=progress_callback,
                )
                downloaded_any = True

            if downloaded_any or not (model_dir / MANIFEST_FILENAME).is_file():
                files_map = {
                    name: (model_dir / name).stat().st_size
                    for name in urls
                    if (model_dir / name).is_file()
                }
                manifest = ModelManifest(
                    model_id=normalized,
                    base_version=normalized,
                    dtype="fp32",
                    files=files_map,
                    metadata={"source": f"{self.hf_base_url}/{self.hf_repo}"},
                )
                self.write_manifest(model_dir, manifest)
            return model_dir

        if not model_dir.is_dir():
            available = [m.name for m in self.list_models()]
            raise FileNotFoundError(
                f"Local model {normalized!r} not found in {self.models_dir}. Available: {available}"
            )
        missing = [f for f in ("config.json", "model.pth", "vocab.json") if not (model_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Local model {normalized!r} is missing required files: {missing}")
        return model_dir

    def ensure_base_models(
        self,
        version: str = "v2.0.2",
        *,
        include_dvae: bool = True,
        show_progress: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Path]:
        """Ensure base XTTS checkpoint + DVAE/mel_stats files exist for fine-tuning."""
        normalized = normalize_model_version(version)
        if not self.is_official(normalized):
            raise ValueError(
                f"Base training version must be an official XTTS tag {OFFICIAL_MODEL_VERSIONS}, got {version!r}"
            )

        target_dir = self.get_base_model_dir(normalized)
        target_dir.mkdir(parents=True, exist_ok=True)
        urls = self.base_training_urls(normalized) if include_dvae else self.model_file_urls(normalized)
        resolved: dict[str, Path] = {}
        for filename, url in urls.items():
            dest = target_dir / filename
            if not dest.is_file():
                logger.info(f"[xtts-core] Downloading base training asset {normalized}/{filename}...")
                atomic_download(
                    url,
                    dest,
                    session=self._session,
                    show_progress=show_progress,
                    progress_callback=progress_callback,
                )
            resolved[filename] = dest
        return resolved
