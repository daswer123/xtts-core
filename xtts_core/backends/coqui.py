"""Coqui XTTS v2 backend with dtype control, native streaming, and optional acceleration."""

from __future__ import annotations

from contextlib import nullcontext
import gc
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

from loguru import logger
import numpy as np

from xtts_core.backends.base import SynthesisResult, VoiceLatents
from xtts_core.compat import patch_torchaudio_load, torch_load_weights_only_false
from xtts_core.config import DTypeOption, SynthesisConfig


def _to_float32_numpy(chunk: Any) -> np.ndarray:
    if isinstance(chunk, np.ndarray):
        arr = chunk.astype(np.float32, copy=False)
    elif hasattr(chunk, "detach"):
        arr = chunk.detach().cpu().float().numpy()
    else:
        arr = np.asarray(chunk, dtype=np.float32)
    return np.clip(arr.reshape(-1), -1.0, 1.0)


class CoquiXttsBackend:
    """Coqui ``coqui-tts`` XTTS v2 backend.

    Features:
    - Automatic or explicit dtype selection (``auto``, ``fp16``, ``bf16``, ``fp32``)
    - Native ``Xtts.inference_stream()`` without ``RealtimeTTS``
    - Optional partial ``torch.compile(model.hifigan_decoder)`` (leaves autoregressive GPT intact)
    - Optional DeepSpeed with clean automatic fallback when unavailable
    """

    name: str = "coqui"

    def __init__(
        self,
        *,
        device: str = "auto",
        dtype: DTypeOption = "auto",
        use_deepspeed: bool = False,
        compile_decoder: bool = False,
    ) -> None:
        self._requested_device = device
        self._requested_dtype: DTypeOption = dtype
        self.use_deepspeed = use_deepspeed
        self.compile_decoder = compile_decoder

        self.model: Any = None
        self.model_id: str | None = None
        self.device: str = "cpu"
        self.active_dtype: str = "fp32"
        self._autocast_dtype: Any = None
        self.deepspeed_active: bool = False
        self.decoder_compiled: bool = False

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def _resolve_device(self, torch_mod: Any) -> str:
        req = self._requested_device.lower()
        if req == "auto":
            if torch_mod.cuda.is_available():
                return "cuda"
            if getattr(getattr(torch_mod, "backends", None), "mps", None) and torch_mod.backends.mps.is_available():
                return "mps"
            return "cpu"
        if req.startswith("cuda") and not torch_mod.cuda.is_available():
            logger.warning(f"[coqui] Requested {req!r} but CUDA is unavailable; falling back to cpu.")
            return "cpu"
        return req

    def _resolve_dtype(self, torch_mod: Any, device: str) -> tuple[str, Any]:
        is_cuda = device.startswith("cuda")
        req = self._requested_dtype

        if not is_cuda:
            if req in ("fp16", "bf16"):
                logger.warning(f"[coqui] dtype={req} is not supported on {device}; using fp32.")
            return "fp32", torch_mod.float32

        if req == "auto":
            bf16_supported = getattr(torch_mod.cuda, "is_bf16_supported", lambda: False)()
            if bf16_supported:
                return "bf16", torch_mod.bfloat16
            return "fp16", torch_mod.float16
        if req == "bf16":
            return "bf16", torch_mod.bfloat16
        if req == "fp16":
            return "fp16", torch_mod.float16
        return "fp32", torch_mod.float32

    def _try_compile_decoder(self, torch_mod: Any) -> bool:
        compile_fn = getattr(torch_mod, "compile", None)
        decoder = getattr(self.model, "hifigan_decoder", None)
        if not callable(compile_fn) or decoder is None:
            return False
        try:
            self.model.hifigan_decoder = compile_fn(decoder, mode="reduce-overhead")
            logger.info("[coqui] Compiled hifigan_decoder with torch.compile(mode='reduce-overhead').")
            return True
        except Exception as exc:
            logger.warning(f"[coqui] torch.compile(hifigan_decoder) failed ({exc}); running eager.")
            return False

    def load(self, model_dir: Path, *, model_id: str) -> None:
        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        if self.is_loaded:
            self.unload()

        config_path = model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"XTTS config.json not found in {model_dir}")

        patch_torchaudio_load(torch_module=torch)

        target_device = self._resolve_device(torch)
        dtype_name, torch_dtype = self._resolve_dtype(torch, target_device)

        config = XttsConfig()
        config.load_json(str(config_path))
        model = Xtts.init_from_config(config)

        ds_requested = self.use_deepspeed and target_device.startswith("cuda")
        ds_active = False

        with torch_load_weights_only_false(torch):
            if ds_requested:
                try:
                    model.load_checkpoint(
                        config,
                        checkpoint_dir=str(model_dir),
                        use_deepspeed=True,
                        eval=True,
                    )
                    ds_active = True
                except Exception as exc:
                    logger.warning(
                        f"[coqui] DeepSpeed load failed ({exc}); falling back to standard PyTorch."
                    )
                    model = Xtts.init_from_config(config)
                    model.load_checkpoint(
                        config,
                        checkpoint_dir=str(model_dir),
                        use_deepspeed=False,
                        eval=True,
                    )
            else:
                model.load_checkpoint(
                    config,
                    checkpoint_dir=str(model_dir),
                    use_deepspeed=False,
                    eval=True,
                )

        model.to(target_device)
        # Keep model weights in fp32 so speaker_encoder (which expects float32 audio)
        # never crashes with HalfTensor vs FloatTensor; apply fp16/bf16 via autocast
        # during synthesize()/stream() when DeepSpeed is not active.
        autocast_dtype = (
            torch_dtype
            if target_device.startswith("cuda") and not ds_active and dtype_name in ("fp16", "bf16")
            else None
        )

        self.model = model
        self.model_id = model_id
        self.device = target_device
        self.active_dtype = dtype_name
        self._autocast_dtype = autocast_dtype
        self.deepspeed_active = ds_active
        self.decoder_compiled = self._try_compile_decoder(torch) if self.compile_decoder else False

    def unload(self) -> None:
        if self.model is not None:
            self.model = None
        self.model_id = None
        self.deepspeed_active = False
        self.decoder_compiled = False
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def to_device(self, device: str) -> None:
        if self.model is None or device == self.device:
            return
        self.model.to(device)
        self.device = device
        if device == "cpu":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _ensure_loaded(self) -> None:
        if self.model is None:
            raise RuntimeError("CoquiXttsBackend model is not loaded. Call load() first.")

    def _align_latents(self, latents: VoiceLatents) -> tuple[Any, Any]:
        gpt_cond = latents.gpt_cond_latent
        spk_emb = latents.speaker_embedding
        if hasattr(gpt_cond, "to"):
            gpt_cond = gpt_cond.to(self.device)
        if hasattr(spk_emb, "to"):
            spk_emb = spk_emb.to(self.device)
        return gpt_cond, spk_emb

    def get_latents(self, wav_paths: Sequence[Path], config: SynthesisConfig) -> VoiceLatents:
        self._ensure_loaded()
        audio_paths = [str(p) for p in wav_paths]
        gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
            audio_path=audio_paths,
            gpt_cond_len=config.gpt_cond_len,
            max_ref_length=config.max_ref_len,
            sound_norm_refs=config.sound_norm_refs,
        )
        return VoiceLatents(
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
        )

    def _autocast_context(self) -> Any:
        if self._autocast_dtype is None or not self.device.startswith("cuda") or self.deepspeed_active:
            return nullcontext()
        try:
            import torch

            return torch.amp.autocast("cuda", dtype=self._autocast_dtype)
        except Exception:
            return nullcontext()

    def synthesize(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> SynthesisResult:
        self._ensure_loaded()
        start = time.perf_counter()
        gpt_cond, spk_emb = self._align_latents(latents)

        with self._autocast_context():
            out = self.model.inference(
                text=text,
                language=config.language,
                gpt_cond_latent=gpt_cond,
                speaker_embedding=spk_emb,
                temperature=config.temperature,
                length_penalty=config.length_penalty,
                repetition_penalty=config.repetition_penalty,
                top_k=config.top_k,
                top_p=config.top_p,
                speed=config.speed,
                enable_text_splitting=config.enable_text_splitting,
            )
        wav = _to_float32_numpy(out["wav"])
        return SynthesisResult(
            wav=wav,
            sample_rate=config.sample_rate,
            latency_seconds=time.perf_counter() - start,
        )

    def stream(
        self,
        text: str,
        latents: VoiceLatents,
        config: SynthesisConfig,
    ) -> Iterator[np.ndarray]:
        self._ensure_loaded()
        gpt_cond, spk_emb = self._align_latents(latents)

        with self._autocast_context():
            chunks = self.model.inference_stream(
                text=text,
                language=config.language,
                gpt_cond_latent=gpt_cond,
                speaker_embedding=spk_emb,
                stream_chunk_size=config.stream_chunk_size,
                overlap_wav_len=config.overlap_wav_len,
                temperature=config.temperature,
                length_penalty=config.length_penalty,
                repetition_penalty=config.repetition_penalty,
                top_k=config.top_k,
                top_p=config.top_p,
                speed=config.speed,
                enable_text_splitting=config.enable_text_splitting,
            )
            for chunk in chunks:
                if isinstance(chunk, list):
                    import torch

                    chunk = torch.cat(chunk, dim=0)
                yield _to_float32_numpy(chunk)
