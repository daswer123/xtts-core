<div align="center">

# xtts-core

**One clean XTTS v2 engine underneath `xtts-api-server`, `xtts-webui`, and `xtts-finetune-webui`.**

[![Version](https://img.shields.io/badge/version-0.1.0-0ea5e9?style=flat-square)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%20--%203.12-3b82f6?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MPL--2.0-10b981?style=flat-square)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-Coqui%20%7C%20Auralis-f59e0b?style=flat-square)](#pluggable-backends-coqui--auralis)

**English** | [Русский](README.ru.md)

*Zero duplicated ML glue. Zero `RealtimeTTS` hacks. Native streaming, instant voice caching, PyTorch 2.6+ compatibility, and one-call fine-tune export — packaged as a lightweight Python core.*

</div>

---

<table>
<tr>
<td width="33%"><b><a href="#why-xtts-core-before--after">One Core, Three Apps</a></b><br>Stop fixing the same XTTS bug three times across API server, WebUI, and trainer.</td>
<td width="33%"><b><a href="#instant-synthesis--native-streaming">Native Sync &amp; Async Streaming</a></b><br>Direct PCM16 &amp; float32 streaming with zero <code>RealtimeTTS</code> wrapper overhead.</td>
<td width="33%"><b><a href="#voicecache-zero-re-encoding">Self-Invalidating VoiceCache</a></b><br>Thread-safe RAM LRU + disk <code>.pt</code> keyed by model ID, file mtime, and size.</td>
</tr>
<tr>
<td width="33%"><b><a href="#pluggable-backends-coqui--auralis">Coqui + Auralis Backends</a></b><br>Switch from standard Coqui XTTS to vLLM-powered Auralis with one config flag.</td>
<td width="33%"><b><a href="#fine-tuning--clean-export">Resumable Fine-Tuning &amp; Export</a></b><br>VRAM presets (8/12/24 GB), Whisper dataset builder, optimizer/DVAE stripping, <code>manifest.json</code>.</td>
<td width="33%"><b><a href="#quick-start">Lean Dependency Tree</a></b><br>No forced <code>torch</code> wheel lock, no FastAPI, no Gradio. Pay only for the extras you need.</td>
</tr>
</table>

---

## Why `xtts-core`? (Before → After)

| Pain point | Before (3 separate repos) | Now (`xtts-core`) |
|---|---|---|
| **PyTorch 2.6+ `weights_only=True`** | Copy-pasted monkey-patches drifting out of sync | One thread-safe `compat` layer with safe globals & context manager |
| **Voice conditioning** | Recomputed on every restart or silently stale after editing a WAV | Thread-safe RAM LRU + `.pt` disk cache auto-invalidated on `mtime_ns` / `size` / `model_id` |
| **Streaming audio** | Heavy `RealtimeTTS` wrapper + blocking generators | Native `Xtts.inference_stream()` + non-blocking `astream()` & `astream_pcm16()` |
| **Model downloads** | Partial `.pth` files left behind on network drops | Atomic `.part` → `os.replace` downloads + structured `manifest.json` |
| **Fine-tuned checkpoints** | Bloated 5+ GB files carrying optimizer & DVAE states | One-call `export_model(..., fp16=True)` strips optimizer/DVAE & writes `manifest.json` |
| **Hardware tuning** | Guessing `batch_size`, `grad_accum`, and `lowvram` by trial and error | Built-in `VRAM_PROFILES` for `8gb`, `12gb`, and `24gb` GPUs |

---

## Instant Synthesis & Native Streaming

```python
import asyncio
from xtts_core import EngineConfig, SynthesisConfig, XttsEngine

config = EngineConfig.from_vram_profile(
    "12gb",
    model_dir="./models",
    speakers_dir="./speakers",
    model_version="v2.0.2",
)

engine = XttsEngine(config)
engine.load()

# 1. Full synthesis (returns float32 numpy waveform + optionally writes WAV)
result = engine.synthesize(
    "Hello! Punctuation, quotes, and pauses stay intact.",
    speaker="alice",
    config=SynthesisConfig(language="en", temperature=0.75),
    output_path="out.wav",
)
print(f"{result.duration_seconds:.2f}s generated in {result.latency_seconds:.2f}s")

# 2. Non-blocking async PCM16 streaming (ideal for FastAPI / WebSockets)
async def stream_to_client():
    async for chunk in engine.astream_pcm16(
        "Streaming directly from XTTS without RealtimeTTS.",
        speaker="alice",
        include_wav_header=True,
    ):
        send_bytes(chunk)

asyncio.run(stream_to_client())
```

---

## `VoiceCache`: Zero Re-Encoding

Speaker latents are cached in a thread-safe RAM LRU and optionally persisted as `.pt` files on disk. Edit `alice.wav` or switch from `v2.0.2` to a fine-tuned checkpoint — the cache key `(model_id, resolved_paths + mtime_ns + size)` changes automatically, so stale voices are impossible.

```python
from xtts_core import EngineConfig, XttsEngine

engine = XttsEngine(
    EngineConfig(
        model_dir="./models",
        speakers_dir="./speakers",
        voice_cache_size=128,
        voice_cache_dir="./cache/voices",  # optional persistent .pt cache
    )
)
engine.load()

# First call computes & caches latents; subsequent calls hit RAM/disk instantly.
engine.synthesize("First line.", speaker="narrator")
engine.synthesize("Second line.", speaker="narrator")

# Hot-swap model: cache automatically isolates latents per model_id.
engine.switch_model("my_finetuned_voice")
```

---

## Pluggable Backends: Coqui & Auralis

`CoquiXttsBackend` works everywhere (Windows, Linux, macOS, CUDA, CPU) with `auto`/`fp16`/`bf16`/`fp32` dtype control, optional partial `torch.compile(hifigan_decoder)`, and automatic DeepSpeed fallback.

On Linux / WSL2 with CUDA, flip one setting to run **Auralis** (vLLM-accelerated XTTS):

```python
from xtts_core import EngineConfig, XttsEngine

engine = XttsEngine(
    EngineConfig(
        backend="auralis",       # requires: pip install "xtts-core[auralis]"
        model_dir="./models",
        speakers_dir="./speakers",
    )
)
engine.load("v2.0.2")
```

---

## Fine-Tuning & Clean Export

The `xtts_core.train` subpackage is lazy-loaded (zero overhead for inference-only installs). Build an idempotent Whisper dataset, fine-tune with automatic checkpoint resume, and export a lean inference checkpoint with `manifest.json`:

```python
from xtts_core import TrainConfig
from xtts_core.train import DatasetBuilder, GPTFineTuner, export_model

# 1. Whisper dataset builder (compute_type fallback + idempotent skip with duration tracking)
dataset = DatasetBuilder(whisper_model="large-v3").build(
    audio_files=["./raw/episode1.wav", "./raw/episode2.wav"],
    output_dir="./training/dataset",
    language="en",
    speaker_name="narrator",
)

# 2. Fine-tune GPT with a 12 GB VRAM preset and live progress callbacks (SSE / UI ready)
train_cfg = TrainConfig.from_vram_profile("12gb", language="en", num_epochs=10)
train_result = GPTFineTuner(
    train_cfg,
    progress_callback=lambda ev: print(f"[{ev.stage}] {ev.message}"),
).train(dataset.train_csv, dataset.eval_csv)

# 3. Strip optimizer & DVAE weights, downcast to fp16, write atomically + manifest.json
exported = export_model(
    train_result.best_model_path,
    output_dir="./models/narrator_v1",
    model_id="narrator_v1",
    language="en",
    fp16=True,
    copy_assets={
        "config.json": train_result.config_path,
        "vocab.json": train_result.vocab_path,
        "speakers_xtts.pth": train_result.speakers_path,
    },
)
```

---

## Everything Else You Expect (Yes, It's Built In)

| | | | |
|---|---|---|---|
| **17 XTTS v2 languages** + aliases (`zh` → `zh-cn`) | **Punctuation-safe** `clean_text` & `split_sentences` | **RIFF/WAVE + `>=0.33s`** voice sample validation | **Path-traversal guards** on voices & models |
| **`lowvram` offloading** (GPU ↔ CPU per call) | **Thread-safe `RLock`** across load / switch / stream | **Pydantic v2** validated configs | **MPL-2.0** license (XTTS-compatible) |

---

## Quick Start

Install PyTorch for your CUDA/CPU platform first, then install `xtts-core` with only the extras you need:

```bash
# Base inference core (Coqui XTTS backend)
pip install xtts-core

# With fine-tuning stack (faster-whisper, coqui-tts-trainer, pandas)
pip install "xtts-core[train]"

# With Auralis vLLM backend (Linux / WSL2 + CUDA)
pip install "xtts-core[auralis]"

# With DeepSpeed acceleration
pip install "xtts-core[deepspeed]"
```

<details>
<summary><b>Development & offline test suite</b></summary>

```bash
uv venv
uv pip install -e ".[dev]"
pytest -v
uv build
```

</details>

---

<div align="center">

Licensed under [MPL-2.0](LICENSE) · Built as the shared ML foundation for the `xtts-*` ecosystem.

</div>
