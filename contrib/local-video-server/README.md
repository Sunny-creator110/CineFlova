# Local AI Video Sidecar (`Wan2.2` / `LTX-Video`)

Standalone FastAPI GPU worker that runs open text-to-video models (`LTX-Video`, `Wan2.2`, `Wan2.1-1.3B`) in an **isolated Python environment** so `MoneyPrinterTurbo` never imports `torch` or `diffusers`.

## 1. Install (separate venv)

```bash
cd contrib/local-video-server
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

# Install CUDA PyTorch first (example: CUDA 12.4):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Ensure `ffmpeg` (and optionally `ffprobe`) is installed on `PATH`.

## 2. Start the Sidecar Server

```bash
uvicorn server:app --host 127.0.0.1 --port 8188
```

Verify it is healthy:

```bash
curl http://127.0.0.1:8188/health
```

## 3. Connect to MoneyPrinterTurbo (`config.toml`)

```toml
[app]
video_source = "local_ai_video"
local_ai_video_base_url = "http://127.0.0.1:8188"
local_ai_video_model = "ltx-video"   # or "wan2.2" / "wan2.1-1.3b"
local_ai_video_poll_interval = 3
local_ai_video_run_timeout = 1800
```

In Docker (`docker-compose.yml`), set `local_ai_video_base_url = "http://host.docker.internal:8188"` when the sidecar runs on the host GPU.

## 4. VRAM & Coexistence Notes (12–16 GB NVIDIA GPUs)

- `engine.py` enables model CPU offload (`enable_model_cpu_offload()`), VAE slicing, and VAE tiling, uses `bfloat16`/`float16`, and **explicitly unloads the diffusion pipeline + clears CUDA cache after every clip** (`del pipe; gc.collect(); torch.cuda.empty_cache()`).
- Recommended split when running Ollama + Whisper + local video sidecar on one GPU:
  - Keep `[whisper]` on CPU: `device = "cpu"`, `compute_type = "int8"`.
  - Keep Ollama `OLLAMA_KEEP_ALIVE` modest (default `5m`, or smaller like `1m`) so LLM weights do not linger during diffusion.
  - Set `video_codec = "h264_nvenc"` in `[app]` for hardware-accelerated final rendering.
- Environment overrides on the sidecar:
  - `LOCAL_AI_DEFAULT_MODEL` (`ltx-video` | `wan2.2` | `wan2.1-1.3b` | HuggingFace repo ID)
  - `LOCAL_AI_NUM_INFERENCE_STEPS` (default `25`)
  - `LOCAL_AI_OUTPUT_DIR` (default `contrib/local-video-server/outputs`)
