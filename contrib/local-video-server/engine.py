"""Diffusers inference wrapper for local Wan2.2 / Wan2.1 / LTX-Video generation.

Designed for 12-16 GB NVIDIA GPUs: enables CPU offload and VAE slicing/tiling,
exports validated MP4 clips, and always unloads weights + clears CUDA cache
after each job so Ollama / NVENC can share the GPU.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "ltx-video": (
        "ltx",
        os.getenv("LOCAL_AI_LTX_REPO", "Lightricks/LTX-Video"),
    ),
    "wan2.2": (
        "wan",
        os.getenv("LOCAL_AI_WAN22_REPO", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
    ),
    "wan2.1-1.3b": (
        "wan",
        os.getenv("LOCAL_AI_WAN21_REPO", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
    ),
}

# Dimensions divisible by 32 tailored for 12-16 GB VRAM memory budgets.
ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (480, 832),
    "16:9": (832, 480),
    "1:1": (640, 640),
}


@dataclass(frozen=True)
class GenerationResult:
    output_path: Path
    duration_seconds: float
    width: int
    height: int


def _resolve_model(model_name: str | None) -> tuple[str, str]:
    key = (model_name or os.getenv("LOCAL_AI_DEFAULT_MODEL", "ltx-video")).strip()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    family = "wan" if "wan" in key.lower() else "ltx"
    return family, key


def _select_torch_dtype(torch_mod):
    if torch_mod.cuda.is_available():
        if hasattr(torch_mod.cuda, "is_bf16_supported") and torch_mod.cuda.is_bf16_supported():
            return torch_mod.bfloat16
        return torch_mod.float16
    return torch_mod.float32


def _configure_vram_optimizations(pipe) -> None:
    """Apply memory optimizations suitable for 12-16 GB VRAM cards."""
    for method_name in (
        "enable_model_cpu_offload",
        "enable_vae_tiling",
        "enable_vae_slicing",
        "enable_attention_slicing",
    ):
        method = getattr(pipe, method_name, None)
        if callable(method):
            try:
                method()
            except Exception:
                pass


def validate_and_probe_mp4(mp4_path: Path, expected_duration: float) -> float:
    """Validate stream integrity with ffmpeg and read actual clip duration via ffprobe."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary was not found on PATH; cannot validate output MP4")

    decode_proc = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(mp4_path), "-map", "0:V:0", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if decode_proc.returncode != 0:
        detail = decode_proc.stderr.strip() or f"exit code {decode_proc.returncode}"
        raise RuntimeError(f"Generated MP4 failed ffmpeg validation: {detail}")

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        probe_proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(mp4_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if probe_proc.returncode == 0:
            try:
                payload = json.loads(probe_proc.stdout or "{}")
                duration = float(payload["format"]["duration"])
                if duration > 0:
                    return duration
            except (KeyError, TypeError, ValueError):
                pass
    return float(expected_duration)


def cuda_status() -> dict[str, object]:
    """Return lightweight device capability info without importing diffusers."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {"torch_installed": False, "cuda_available": False, "device": "cpu"}
    available = bool(torch.cuda.is_available())
    name = torch.cuda.get_device_name(0) if available else "cpu"
    return {"torch_installed": True, "cuda_available": available, "device": name}


def generate_clip(
    *,
    prompt: str,
    aspect_ratio: str,
    duration_seconds: int,
    output_path: Path,
    model_name: str | None = None,
    progress_callback=None,
) -> GenerationResult:
    """Generate a single MP4 clip on GPU and release all VRAM before returning."""
    if aspect_ratio not in ASPECT_DIMENSIONS:
        raise ValueError(f"Unsupported aspect_ratio '{aspect_ratio}'; expected 9:16, 16:9, or 1:1")

    width, height = ASPECT_DIMENSIONS[aspect_ratio]
    clamped_seconds = max(2, min(int(duration_seconds or 5), 10))
    family, repo_id = _resolve_model(model_name)

    torch = importlib.import_module("torch")
    diffusers = importlib.import_module("diffusers")

    dtype = _select_torch_dtype(torch)
    fps = 16 if family == "wan" else 24
    # Align frame counts to pipeline multiples (8*k + 1 for LTX, 4*k + 1 for Wan).
    raw_frames = clamped_seconds * fps
    step = 8 if family == "ltx" else 4
    num_frames = max(step + 1, ((raw_frames - 1) // step) * step + 1)
    num_steps = int(os.getenv("LOCAL_AI_NUM_INFERENCE_STEPS", "25"))

    pipe = None
    try:
        if progress_callback:
            progress_callback(0.1)

        if family == "wan":
            pipeline_cls = getattr(diffusers, "WanPipeline", diffusers.DiffusionPipeline)
        else:
            pipeline_cls = getattr(diffusers, "LTXPipeline", diffusers.DiffusionPipeline)

        pipe = pipeline_cls.from_pretrained(repo_id, torch_dtype=dtype)
        _configure_vram_optimizations(pipe)
        if not torch.cuda.is_available():
            pipe = pipe.to("cpu")

        if progress_callback:
            progress_callback(0.3)

        output = pipe(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted, watermark, text",
            width=width,
            height=height,
            num_frames=num_frames,
            num_inference_steps=num_steps,
            guidance_scale=3.0 if family == "ltx" else 5.0,
        )
        frames = output.frames[0]

        if progress_callback:
            progress_callback(0.85)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        diffusers.utils.export_to_video(frames, str(output_path), fps=fps)
        measured_duration = validate_and_probe_mp4(
            output_path, expected_duration=num_frames / float(fps)
        )

        if progress_callback:
            progress_callback(1.0)

        return GenerationResult(
            output_path=output_path,
            duration_seconds=measured_duration,
            width=width,
            height=height,
        )
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
