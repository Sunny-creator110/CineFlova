# Free & Local AI Setup Guide (Ollama + NVIDIA NIM + Local GPU Sidecar)

This guide covers running MoneyPrinterTurbo without paid cloud AI dependencies:

1. **Ollama** (local LLM for video scripts & keywords)
2. **NVIDIA NIM** (free-tier API or self-hosted NIM container for LLM and/or text-to-video)
3. **Local AI Video Sidecar** (`contrib/local-video-server/`, running Wan2.2 / LTX-Video in an isolated GPU Python environment)

---

## Recommended GPU VRAM Split (12–16 GB NVIDIA GPU)

When generating both scripts (`Ollama`), subtitles (`Whisper`), and video footage (`local_ai_video`) on one machine, keep models from competing for VRAM simultaneously:

```toml
[app]
llm_provider = "ollama"
ollama_model_name = "qwen3:8b"
video_source = "local_ai_video"
local_ai_video_base_url = "http://127.0.0.1:8188"
local_ai_video_model = "ltx-video"

# Hardware-accelerated final render (automatically falls back to libx264 if unavailable)
video_codec = "h264_nvenc"

[whisper]
# Keep Faster-Whisper on CPU int8 so GPU VRAM stays free for Ollama and diffusion
device = "cpu"
compute_type = "int8"
```

### Memory Coexistence Notes

- **Ollama `keep_alive`**: Leave Ollama's default (`5m`) or lower `OLLAMA_KEEP_ALIVE` (for example `1m` or `30s`) if you want script/keyword LLM weights evicted quickly before video diffusion begins.
- **Diffusion Cleanup**: `contrib/local-video-server/engine.py` enables model CPU offload, VAE tiling/slicing, and explicitly deletes the pipeline + calls `torch.cuda.empty_cache()` after each clip so VRAM is returned cleanly.
- **FFmpeg Rendering**: Setting `video_codec = "h264_nvenc"` speeds up Stage 6 rendering on NVIDIA GPUs; `app/services/video.py` probes `ffmpeg -encoders` and safely falls back to `libx264` if NVENC is unavailable.
- **Edge TTS + Subtitles**: Keeping `subtitle_provider = "edge"` with an Edge TTS voice avoids loading Whisper weights altogether while remaining completely free.

---

## Sidecar Quickstart

See [`contrib/local-video-server/README.md`](../contrib/local-video-server/README.md) for installing CUDA PyTorch in a separate virtual environment and starting:

```bash
uvicorn server:app --host 127.0.0.1 --port 8188
```

MoneyPrinterTurbo checks `GET {local_ai_video_base_url}/health` during Stage 0 **preflight** before running LLM or TTS stages, so misconfigured or stopped sidecars fail fast without wasting time.
