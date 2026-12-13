<div align="center">

# CineFlova

### Cinematic AI Video Production Workstation

Start with a **topic**, **keyword**, or **custom script** — CineFlova writes your script, matches stock or AI-generated footage, synthesizes voiceovers, styles synchronized subtitles, mixes background music, and renders HD short-form or landscape videos.

[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-E58A48.svg)](LICENSE)

[English Docs](README-en.md) · [日本語](README-ja.md) · [License](LICENSE)

</div>

---

## Overview

**CineFlova** is a full-stack AI video creation studio built with **Streamlit** (WebUI), **FastAPI** (REST API), and **MoviePy / FFmpeg** (video pipeline), based on [harry0703/MoneyPrinterTurbo](https://github.com/harry0703/MoneyPrinterTurbo).

It provides a dark, studio-grade production workstation organized into four dedicated stages:

1. **Script Studio (`SCENE 01`)** — Generate multilingual scripts and search keywords with configurable LLMs, custom prompts, and candidate comparison.
2. **Video Studio (`REEL 02`)** — Pull stock footage (Pexels, Pixabay, Coverr), generate AI video/image clips, or upload local media with transition, aspect ratio (`9:16`, `16:9`, `1:1`), fit mode, speed, and concurrency controls.
3. **Audio Studio (`MIX 03`)** — Synthesize narration via Edge TTS (free, no API key required) or cloud/self-hosted TTS providers, preview voices, or upload custom voiceovers and mix background music independently.
4. **Subtitle Studio (`TYPE 04`)** — Customize fonts, positions, animations, colors, outlines, and rounded backgrounds with a live `SAFE FRAME` typography preview.

---

## Core Features

- **Multiple Workflows**: Interactive WebUI (`webui/Main.py`), FastAPI service (`main.py`), and pure CLI mode (`cli.py`).
- **Flexible LLM Support**: Compatible with Google Gemini, OpenAI, Anthropic Claude, DeepSeek, Moonshot/Kimi, Qwen, Groq, OpenRouter, **NVIDIA NIM** (`nvidia_nim`), **Ollama** (`ollama` with JSON-mode term extraction and model presets such as `qwen3:8b`, `gemma3:9b`, `llama3.1:8b`, `llama3.2:3b`), and other OpenAI-compatible endpoints.
- **AI Video, Image & Stock Footage**: Supports stock libraries (Pexels, Pixabay, Coverr, Aigei), commercial AI video/image providers, **NVIDIA NIM Text-to-Video** (`nvidia_nim_video`), and **Local AI (GPU)** (`local_ai_video`) via the standalone `contrib/local-video-server` HTTP sidecar (LTX-Video / Wan2.2).
- **Voiceover & Music**: Built-in Edge TTS, Azure Speech, ElevenLabs, MiniMax, Fish Audio, Kokoro, Gemini TTS, custom audio upload, and preset/custom/AI background music.
- **Subtitles**: Automatic timing from Edge TTS or local `faster-whisper` transcription, with sentence or word-level styling.
- **Task Manager & Presets**: Track active renders, preview/download completed outputs, restore previous task parameters, and import/export settings presets or encrypted key backups.

---

## Tech Stack & Dependencies

- **Python**: `3.11+` (recommended `3.11`, pinned in `.python-version`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (`pyproject.toml` + `uv.lock`; legacy `requirements.txt` also included)
- **WebUI**: `streamlit`, `streamlit-tour`, custom HTML/CSS/JS components
- **Backend API**: `fastapi`, `uvicorn`, `pydantic`
- **Media & AI**: `moviepy`, `imageio-ffmpeg`, `av`, `pydub`, `faster-whisper`, `edge-tts`, `openai`, `google-genai`, `litellm`, `khatt`, `freetype-py`

---

## Local Setup Guide

### 1. Prerequisites

- Python `3.11` or later (or [`uv`](https://docs.astral.sh/uv/getting-started/installation/) which installs Python 3.11 automatically)
- Git
- FFmpeg (downloaded automatically via `imageio-ffmpeg`, or configure a system binary via `IMAGEIO_FFMPEG_EXE` / `config.toml`)

### 2. Clone the Repository

```bash
git clone https://github.com/Sunny-creator110/CineFlova.git
cd CineFlova
```

### 3. Install Dependencies

Using **`uv`** (recommended):

```bash
uv python install 3.11
uv sync --frozen
```

Or using **`venv` + `pip`**:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Configure Environment & API Keys

- **App configuration**: On first launch, `config.toml` is created automatically from `config.example.toml` (or copy it manually: `cp config.example.toml config.toml`). Never commit `config.toml`.
- **Optional `.env` variables**: Copy `.env.example` to `.env` if you prefer supplying environment variables.
- You can enter LLM, stock media, and TTS API keys directly in the WebUI **Settings** dialog.

### 5. Run CineFlova

**Launch the WebUI:**

```powershell
# Windows
.\webui.bat
```

```bash
# macOS / Linux
sh webui.sh
```

Open **http://127.0.0.1:8501** in your browser.

**Launch the FastAPI Backend (optional):**

```bash
uv run python main.py
```

API docs will be available at `http://127.0.0.1:8080/docs`.

**Run via CLI (optional):**

```bash
uv run python cli.py --help
uv run python cli.py --video-subject "How AI is changing everyday life"
```

### 6. Free & Local AI Mode (Ollama + NVIDIA NIM / Local GPU Sidecar)

CineFlova also supports running script/keyword generation and AI video footage generation using free or self-hosted models:

- **Local LLM via Ollama**: Set `llm_provider = "ollama"` and `ollama_model_name = "qwen3:8b"` (or select a preset in Settings -> LLM Provider). Keyword extraction automatically uses JSON mode with silent fallback for small local models.
- **NVIDIA NIM (LLM & Video)**: Configure `nvidia_nim` / `nvidia_nim_video` in Settings or `config.toml` with a free-tier NVIDIA Build API key (`NVIDIA_API_KEY`).
- **Local GPU Video Sidecar (`Wan2.2` / `LTX-Video`)**: Install and run [`contrib/local-video-server/`](contrib/local-video-server/README.md) in a separate CUDA virtual environment (so the main app never requires `torch` or `diffusers`), then select `video_source = "local_ai_video"`.

See [docs/local-ai-setup.md](docs/local-ai-setup.md) for recommended GPU VRAM settings (`[whisper] device = "cpu"`, `compute_type = "int8"`, and `video_codec = "h264_nvenc"`).

---

## Security Notes

- `config.toml`, `.env`, `.env.*`, `storage/`, `models/`, `.venv/`, `__pycache__/`, and rendered `.mp4` outputs are excluded by `.gitignore`.
- Always use `config.example.toml` and `.env.example` as templates—never commit personal API keys or credentials.

---

## License & Attribution

Licensed under the [MIT License](LICENSE). Built upon the open-source [MoneyPrinterTurbo](https://github.com/harry0703/MoneyPrinterTurbo) project by `harry0703`.

---

## HackOdisha 6.0 additions

> **Pitch:** AI writes the script (Gemini), an Indian-language AI voice reads it (Gnani), and matching stock footage is edited into a finished video.

*CineFlova's default video workflow uses curated **stock footage** (Coverr / Pexels / Pixabay) matched by search keywords; it does **not** generate video with AI unless you explicitly select and configure an AI Video provider. When using **Material Source -> AI Image** (`Cloudflare Workers AI (free)` or `Pollinations (no key)`), scenes are generated as AI images and animated with zoom/pan; this is not AI video generation.*

### What's New

1. **Gnani Vachana TTS (`gnani`)** — First-class Indian-language voiceover support (`bn-IN`, `hi-IN`, `en-IN`, `hi-en`, `ta-IN`, `te-IN`, `kn-IN`, `ml-IN`, `mr-IN`, `pa-IN`, `gu-IN`; Odia is excluded because Gnani does not support it) across `timbre-v3.0` (34 voices) and `timbre-v2.5` (42 voices).
2. **Chunked, Rate-Limit-Aware Speech Pipeline** — Automatically splits scripts under Gnani's 2,048-character limit at sentence boundaries, sends requests sequentially with exponential backoff on `429`/`503`, measures each synthesized WAV chunk's duration, and generates synced subtitles.
3. **Bengali (`bn-IN`) & Hindi (`hi-IN`) Subtitle Typography** — Bundles `NotoSansBengali-Regular.ttf` and `NotoSansDevanagari-Regular.ttf` under `resource/fonts/` and auto-selects them when `bn-IN` or `hi-IN` is picked as Script Language (keeping English defaults untouched).
4. **Free AI Image Storyboarding (`Cloudflare Workers AI (free)` & `Pollinations (no key)`)** — Converts each script segment (capped at up to 10 scenes per video, cached by prompt) into culturally faithful English scene prompts, renders aspect-matched images (`9:16` portrait default) via Cloudflare `@cf/black-forest-labs/flux-1-schnell` or best-effort no-key Pollinations, and animates them with smooth zoom/pan.
5. **Stock Material UI & Warning Fixes** — Syncs the **Material Source** dropdown with the active/configured stock provider (e.g., Coverr) and warns clearly before generation when the selected source lacks an API key.

### Setup (`GEMINI_API_KEY` + `GNANI_API_KEY` + Coverr / Cloudflare Free AI Image)

1. Get your free **Cloudflare Account ID** from the Cloudflare dashboard URL / Workers & Pages overview, and create an API token at `https://dash.cloudflare.com/profile/api-tokens` using the **Workers AI (Read / Edit)** permission template.
2. Enter `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` either in **WebUI Settings -> Material Source Settings -> AI Image -> Cloudflare Workers AI (free)**, in `.env`, or in `config.toml` (or choose **Pollinations (no key)** for best-effort zero-key fallback).

```toml
# config.toml (placeholders only — never commit real keys)
[app]
llm_provider = "gemini"
gemini_api_key = "YOUR_GEMINI_API_KEY"
video_source = "coverr" # or "cloudflare_image" / "pollinations_image"
coverr_api_keys = ["YOUR_COVERR_API_KEY"]

# Free AI Image (Cloudflare Workers AI flux-1-schnell)
cloudflare_account_id = "YOUR_CLOUDFLARE_ACCOUNT_ID"
cloudflare_api_token = "YOUR_CLOUDFLARE_API_TOKEN"
cloudflare_image_model = "@cf/black-forest-labs/flux-1-schnell"

[ui]
tts_server = "gnani"
voice_name = "gnani:Shivani"

[gnani]
api_key = "YOUR_GNANI_API_KEY"
model = "timbre-v3.0"
language = "bn-IN"
voice = "Shivani"
```

### Quick Bengali / Hindi Demo Walkthrough

1. Start the studio (`.\webui.bat` on Windows or `sh webui.sh`) and open `http://127.0.0.1:8501`.
2. In **Script Studio**, pick **Script Language** -> `bn-IN` (or `hi-IN`), enter a topic (e.g., `"কলকাতার ঐতিহ্য ও স্ট্রিট ফুড"`), and click **Generate Video Script & Keywords** (Gemini writes the Bengali/Hindi narration and keeps English search keywords for stock footage).
3. In **Video Studio**, confirm **Material Source** shows `Coverr` (or your configured stock library).
4. In **Audio Studio**, select **Voiceover Service** -> **Gnani**, pick a voice (`Shivani` or `Arko` for `timbre-v3.0`, or `Kirra`/`Dhruva` for `timbre-v2.5`), and test **Voice Sample**.
5. In **Subtitle Studio**, confirm the font switched automatically to `NotoSansBengali-Regular.ttf` (or `NotoSansDevanagari-Regular.ttf`), then click **Generate Video**.

### Smoke Tests

```powershell
$env:GNANI_API_KEY = "YOUR_GNANI_API_KEY"
.\.venv\Scripts\python.exe scripts\smoke_test_gnani.py

$env:CLOUDFLARE_ACCOUNT_ID = "YOUR_CLOUDFLARE_ACCOUNT_ID"
$env:CLOUDFLARE_API_TOKEN = "YOUR_CLOUDFLARE_API_TOKEN"
.\.venv\Scripts\python.exe scripts\smoke_test_image.py
```
