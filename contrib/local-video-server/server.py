"""HTTP sidecar server exposing Wan2.2 / LTX-Video generation to MoneyPrinterTurbo."""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from engine import cuda_status, generate_clip

OUTPUT_DIR = Path(os.getenv("LOCAL_AI_OUTPUT_DIR", Path(__file__).parent / "outputs")).resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MoneyPrinterTurbo Local Video Sidecar", version="0.1.0")
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-video-gpu")
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, "JobState"] = {}


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    aspect_ratio: Literal["9:16", "16:9", "1:1"] = "9:16"
    duration_seconds: int = Field(default=5, ge=1, le=30)
    model: str | None = None


@dataclass
class JobState:
    job_id: str
    status: Literal["queued", "running", "done", "failed"] = "queued"
    progress: float = 0.0
    error: str | None = None
    video_url: str | None = None
    duration: float | None = None


def _run_job(job_id: str, req: GenerateRequest) -> None:
    with _JOBS_LOCK:
        job = _JOBS[job_id]
        job.status = "running"
        job.progress = 0.05

    def on_progress(fraction: float) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].progress = max(0.0, min(1.0, float(fraction)))

    output_path = OUTPUT_DIR / f"{job_id}.mp4"
    try:
        result = generate_clip(
            prompt=req.prompt,
            aspect_ratio=req.aspect_ratio,
            duration_seconds=req.duration_seconds,
            output_path=output_path,
            model_name=req.model,
            progress_callback=on_progress,
        )
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        with _JOBS_LOCK:
            job = _JOBS[job_id]
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
        return

    with _JOBS_LOCK:
        job = _JOBS[job_id]
        job.status = "done"
        job.progress = 1.0
        job.video_url = f"/videos/{output_path.name}"
        job.duration = result.duration_seconds


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "default_model": os.getenv("LOCAL_AI_DEFAULT_MODEL", "ltx-video"),
        **cuda_status(),
    }


@app.post("/generate")
def generate(req: GenerateRequest) -> dict[str, str]:
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        _JOBS[job_id] = JobState(job_id=job_id)
    _EXECUTOR.submit(_run_job, job_id, req)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def status(job_id: str) -> dict[str, object]:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        payload: dict[str, object] = {
            "status": job.status,
            "progress": round(job.progress, 3),
        }
        if job.error:
            payload["error"] = job.error
        if job.video_url:
            payload["video_url"] = job.video_url
        if job.duration is not None:
            payload["duration"] = job.duration
        return payload


@app.get("/videos/{filename}")
def get_video(filename: str) -> FileResponse:
    safe_path = (OUTPUT_DIR / filename).resolve()
    if safe_path.parent != OUTPUT_DIR or safe_path.suffix.lower() != ".mp4" or not safe_path.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path=safe_path, media_type="video/mp4", filename=safe_path.name)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("LOCAL_AI_SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("LOCAL_AI_SERVER_PORT", "8188"))
    uvicorn.run(app, host=host, port=port)
