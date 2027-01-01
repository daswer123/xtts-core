<div align="center">

# xtts-core

**Единое чистое ML-ядро XTTS v2 под `xtts-api-server`, `xtts-webui` и `xtts-finetune-webui`.**

[![Version](https://img.shields.io/badge/version-0.1.0-0ea5e9?style=flat-square)](pyproject.toml)
[![Python](https://img.shields.io/badge/python-3.10%20--%203.12-3b82f6?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MPL--2.0-10b981?style=flat-square)](LICENSE)
[![Backends](https://img.shields.io/badge/backends-Coqui%20%7C%20Auralis-f59e0b?style=flat-square)](#сменные-бэкенды-coqui-и-auralis)

[English](README.md) | **Русский**

*Ноль дублированного ML-клея. Ноль костылей вокруг `RealtimeTTS`. Нативный стриминг, мгновенный кэш голосов, совместимость с PyTorch 2.6+ и чистый экспорт дообученных моделей — в одном лёгком Python-пакете.*

</div>

---

<table>
<tr>
<td width="33%"><b><a href="#зачем-нужен-xtts-core-было--стало">Одно ядро на три проекта</a></b><br>Хватит чинить один и тот же баг XTTS по три раза в API-сервере, WebUI и тренере.</td>
<td width="33%"><b><a href="#синтез-и-нативный-стриминг">Синхронный и async-стриминг</a></b><br>Прямой поток PCM16 и float32 из XTTS без тяжёлой прослойки <code>RealtimeTTS</code>.</td>
<td width="33%"><b><a href="#voicecache-без-лишних-пересчётов">Умный VoiceCache</a></b><br>Потокобезопасный RAM LRU + кэш на диске <code>.pt</code> с автоинвалидацией по файлу и модели.</td>
</tr>
<tr>
<td width="33%"><b><a href="#сменные-бэкенды-coqui-и-auralis">Бэкенды Coqui и Auralis</a></b><br>Переход со стандартного Coqui XTTS на быстрый vLLM-движок Auralis одной строкой конфига.</td>
<td width="33%"><b><a href="#дообучение-и-чистый-экспорт">Дообучение и экспорт</a></b><br>Профили под 8/12/24 ГБ VRAM, сборка датасета на Whisper, вырезка optimizer/DVAE и <code>manifest.json</code>.</td>
<td width="33%"><b><a href="#быстрый-старт">Чистые зависимости</a></b><br>Без жёсткой привязки к <code>torch</code>, без FastAPI и Gradio. Ставишь только нужные extras.</td>
</tr>
</table>

---

## Зачем нужен `xtts-core`? (Было → Стало)

| Боль | Было (три отдельных репозитория) | Стало (`xtts-core`) |
|---|---|---|
| **PyTorch 2.6+ `weights_only=True`** | Скопированные патчи, которые разъезжались между проектами | Один потокобезопасный слой совместимости с безопасными глобалами и контекст-менеджером |
| **Голосовые латенты** | Пересчёт при каждом старте или устаревший кэш после замены WAV | Потокобезопасный RAM LRU + `.pt` на диске с ключом по `(model_id, путь + mtime_ns + size)` |
| **Потоковая озвучка** | Тяжёлая обёртка `RealtimeTTS` и блокирующие циклы | Нативный `Xtts.inference_stream()` + неблокирующие `astream()` и `astream_pcm16()` |
| **Загрузка моделей** | Битые недокачанные `.pth` после обрыва сети | Атомарное скачивание `.part` → `os.replace` и аккуратный `manifest.json` |
| **Чекпоинты после обучения** | Раздутые файлы на 5+ ГБ с состоянием оптимизатора и DVAE | Один вызов `export_model(..., fp16=True)` вычищает лишнее и создаёт `manifest.json` |
| **Подбор под видеокарту** | Ручной перебор `batch_size`, `grad_accum` и `lowvram` до OOM | Готовые профили `VRAM_PROFILES` под видеокарты `8gb`, `12gb` и `24gb` |

---

## Синтез и нативный стриминг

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

# 1. Полный синтез (возвращает float32 numpy-сигнал и при желании сохраняет WAV)
result = engine.synthesize(
    "Привет! Знаки препинания, кавычки и паузы остаются на своих местах.",
    speaker="alice",
    config=SynthesisConfig(language="ru", temperature=0.75),
    output_path="out.wav",
)
print(f"{result.duration_seconds:.2f} с аудио за {result.latency_seconds:.2f} с")

# 2. Неблокирующий async-стриминг PCM16 (идеально для FastAPI и WebSockets)
async def stream_to_client():
    async for chunk in engine.astream_pcm16(
        "Потоковая озвучка напрямую из XTTS без RealtimeTTS.",
        speaker="alice",
        include_wav_header=True,
    ):
        send_bytes(chunk)

asyncio.run(stream_to_client())
```

---

## `VoiceCache`: без лишних пересчётов

Голосовые латенты хранятся в потокобезопасном RAM LRU и по желанию сохраняются на диск в `.pt`. Стоит обновить `alice.wav` или переключиться на другую модель — ключ `(model_id, пути + mtime_ns + size)` меняется сам, и старый голос никогда не подсунется по ошибке.

```python
from xtts_core import EngineConfig, XttsEngine

engine = XttsEngine(
    EngineConfig(
        model_dir="./models",
        speakers_dir="./speakers",
        voice_cache_size=128,
        voice_cache_dir="./cache/voices",  # опциональный кэш .pt на диске
    )
)
engine.load()

# Первый вызов считает латенты, следующие мгновенно берут их из кэша
engine.synthesize("Первая фраза.", speaker="narrator")
engine.synthesize("Вторая фраза.", speaker="narrator")

# Горячая смена модели: кэш автоматически разделяет латенты по model_id
engine.switch_model("my_finetuned_voice")
```

---

## Сменные бэкенды: Coqui и Auralis

`CoquiXttsBackend` работает везде (Windows, Linux, macOS, CUDA, CPU), сам выбирает точность (`auto`/`fp16`/`bf16`/`fp32`), умеет точечно ускорять декодер через `torch.compile(hifigan_decoder)` и мягко откатываться с DeepSpeed на обычный PyTorch.

На Linux и WSL2 с CUDA достаточно поменять одно поле, чтобы включить **Auralis** (XTTS поверх vLLM):

```python
from xtts_core import EngineConfig, XttsEngine

engine = XttsEngine(
    EngineConfig(
        backend="auralis",       # нужен extra: pip install "xtts-core[auralis]"
        model_dir="./models",
        speakers_dir="./speakers",
    )
)
engine.load("v2.0.2")
```

---

## Дообучение и чистый экспорт

Подпакет `xtts_core.train` загружается лениво и не тянет лишних библиотек при обычном инференсе. Сборка датасета на Whisper, продолжение обучения с последнего чекпоинта и чистый экспорт с `manifest.json`:

```python
from xtts_core import TrainConfig
from xtts_core.train import DatasetBuilder, GPTFineTuner, export_model

# 1. Датасет на Whisper (авто-откат compute_type + идемпотентный пропуск с учётом длительности)
dataset = DatasetBuilder(whisper_model="large-v3").build(
    audio_files=["./raw/episode1.wav", "./raw/episode2.wav"],
    output_dir="./training/dataset",
    language="ru",
    speaker_name="narrator",
)

# 2. Дообучение GPT с профилем под 12 ГБ VRAM и колбэками прогресса для SSE / UI
train_cfg = TrainConfig.from_vram_profile("12gb", language="ru", num_epochs=10)
train_result = GPTFineTuner(
    train_cfg,
    progress_callback=lambda ev: print(f"[{ev.stage}] {ev.message}"),
).train(dataset.train_csv, dataset.eval_csv)

# 3. Вырезка optimizer и DVAE, опциональный fp16, атомарная запись + manifest.json
exported = export_model(
    train_result.best_model_path,
    output_dir="./models/narrator_v1",
    model_id="narrator_v1",
    language="ru",
    fp16=True,
    copy_assets={
        "config.json": train_result.config_path,
        "vocab.json": train_result.vocab_path,
        "speakers_xtts.pth": train_result.speakers_path,
    },
)
```

---

## Всё остальное, к чему ты привык (да, это тоже из коробки)

| | | | |
|---|---|---|---|
| **17 языков XTTS v2** + алиасы (`zh` → `zh-cn`) | **Бережная очистка текста** и разбиение без порчи пунктуации | **Валидация WAV** (`RIFF/WAVE`, не короче `0.33 с`) | **Защита от path traversal** для голосов и моделей |
| **Режим `lowvram`** (выгрузка GPU ↔ CPU) | **Потокобезопасный `RLock`** на загрузку, смену модели и стрим | **Конфиги Pydantic v2** со строгой валидацией | **Лицензия MPL-2.0** (совместима с XTTS) |

---

## Быстрый старт

Сначала поставь `torch` под свою версию CUDA/CPU, а затем `xtts-core` с нужным набором расширений:

```bash
# Базовое ядро для инференса (Coqui XTTS)
pip install xtts-core

# С инструментами дообучения (faster-whisper, coqui-tts-trainer, pandas)
pip install "xtts-core[train]"

# С vLLM-бэкендом Auralis (Linux / WSL2 + CUDA)
pip install "xtts-core[auralis]"

# С ускорением DeepSpeed
pip install "xtts-core[deepspeed]"
```

<details>
<summary><b>Разработка и запуск офлайн-тестов</b></summary>

```bash
uv venv
uv pip install -e ".[dev]"
pytest -v
uv build
```

</details>

---

<div align="center">

Лицензия [MPL-2.0](LICENSE) · Общий ML-фундамент для всей линейки `xtts-*`.

</div>
