"""Hosted or self-hosted NVIDIA NIM asynchronous text-to-video material client."""

import base64
import math
import os
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests
from loguru import logger

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect
from app.providers.llm.transport import sanitize_error_message
from app.services import generation_progress, material_upload
from app.services.video_task_download import (
    DEFAULT_VIDEO_PROMPT_TEMPLATE,
    bounded_seconds,
    download_content,
    prepare_video_prompt,
    validate_http_base_url,
)
from app.utils.request_logging import sanitize_payload, trace_http_call

PROVIDER = "nvidia_nim_video"
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/cosmos-predict2-2b-text2world"
API_KEY_URL = "https://build.nvidia.com/settings/api-keys"
DOCS_URL = "https://build.nvidia.com/models"
MAX_PROMPT_LENGTH = 4000
DEFAULT_PROMPT_TEMPLATE = DEFAULT_VIDEO_PROMPT_TEMPLATE

_TASK_PROGRESS = {
    "queued": "queued",
    "pending": "queued",
    "created": "queued",
    "submitted": "queued",
    "running": "running",
    "processing": "running",
    "in_progress": "running",
    "succeeded": "success",
    "success": "success",
    "completed": "success",
    "done": "success",
    "failed": "failed",
    "error": "failed",
    "cancelled": "failed",
    "canceled": "failed",
}
_TERMINAL_SUCCESS = {"succeeded", "success", "completed", "done"}
_TERMINAL_FAILURE = {"failed", "error", "cancelled", "canceled"}


@dataclass(frozen=True)
class VideoModel:
    label: str
    seconds: int = 5
    resolution: str = "720p"
    supports_square: bool = True


MODELS = {
    DEFAULT_MODEL: VideoModel("NVIDIA Cosmos Predict2 2B", seconds=5, resolution="720p"),
    "nvidia/cosmos-predict1-4b-text2world": VideoModel(
        "NVIDIA Cosmos Predict1 4B", seconds=5, resolution="720p"
    ),
    "nvidia/cosmos-1.0-diffusion-7b-text2world": VideoModel(
        "NVIDIA Cosmos 1.0 7B", seconds=5, resolution="720p"
    ),
}


class NvidiaNimVideoError(RuntimeError):
    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


@dataclass(frozen=True)
class VideoSettings:
    key: str = field(repr=False)
    base_url: str
    model: str
    poll_interval: float
    run_timeout: float
    enrich_prompts: bool = False


def get_api_key(settings: Mapping | None = None) -> str:
    values = config.app if settings is None else settings
    return (
        str(values.get("nvidia_nim_video_api_key") or "").strip()
        or os.getenv("NVIDIA_NIM_VIDEO_API_KEY", "").strip()
        or str(values.get("nvidia_nim_api_key") or "").strip()
        or os.getenv("NVIDIA_API_KEY", "").strip()
    )


def configured_model(settings: Mapping | None = None) -> str:
    values = config.app if settings is None else settings
    return str(values.get("nvidia_nim_video_model") or "").strip() or DEFAULT_MODEL


def configured_base_url(settings: Mapping | None = None) -> str:
    values = config.app if settings is None else settings
    raw = str(values.get("nvidia_nim_video_base_url") or "").strip().rstrip("/")
    return raw or DEFAULT_BASE_URL


def is_enabled(settings: Mapping | None = None) -> bool:
    values = config.app if settings is None else settings
    if not get_api_key(values):
        return False
    try:
        validate_http_base_url(
            configured_base_url(values),
            error_cls=NvidiaNimVideoError,
            label="NVIDIA NIM video",
        )
    except NvidiaNimVideoError:
        return False
    return True


def video_settings(settings: Mapping | None = None) -> VideoSettings:
    values = config.app if settings is None else settings
    key = get_api_key(values)
    if not key:
        raise NvidiaNimVideoError("NVIDIA NIM video generation requires an API key")
    base_url = validate_http_base_url(
        configured_base_url(values),
        error_cls=NvidiaNimVideoError,
        label="NVIDIA NIM video",
    )
    model = configured_model(values)
    enrich = bool(values.get("nvidia_nim_video_enrich_prompts", False))
    return VideoSettings(
        key=key,
        base_url=base_url,
        model=model,
        poll_interval=bounded_seconds(values, "nvidia_nim_video_poll_interval", 5, 2, 60),
        run_timeout=bounded_seconds(values, "nvidia_nim_video_run_timeout", 1800, 30, 7200),
        enrich_prompts=enrich,
    )


def validate_aspect(model: str, video_aspect) -> VideoAspect:
    try:
        aspect = VideoAspect(video_aspect)
    except ValueError:
        raise NvidiaNimVideoError(
            "NVIDIA NIM video requires an aspect ratio of 16:9, 9:16 or 1:1"
        ) from None
    profile = MODELS.get(model)
    if profile and aspect == VideoAspect.square and not profile.supports_square:
        raise NvidiaNimVideoError(f"{profile.label} supports only 16:9 and 9:16")
    return aspect


def prepare_prompt(
    model: str,
    search_term: str,
    *,
    enrich: bool = False,
    app_config=None,
) -> str:
    del model
    return prepare_video_prompt(
        search_term,
        error_cls=NvidiaNimVideoError,
        label="NVIDIA NIM",
        max_length=MAX_PROMPT_LENGTH,
        enrich=enrich,
        app_config=app_config,
    )


def _request(method: str, url: str, **kwargs):
    verify = config.app.get("tls_verify", True)
    if isinstance(verify, str):
        verify = verify.strip().lower() not in {"false", "0", "off", "no", ""}
    return trace_http_call(
        method,
        getattr(requests, method.lower()),
        url,
        proxies=config.proxy,
        verify=bool(verify),
        allow_redirects=False,
        **kwargs,
    )


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _json(response) -> dict:
    try:
        return _object(response.json())
    except ValueError:
        return {}


def _details(body: dict, key: str) -> str:
    error = _object(body.get("error")) or body
    parts = [
        error.get("code"),
        error.get("title"),
        error.get("detail"),
        error.get("message"),
    ]
    message = " ".join(str(item) for item in parts if item)
    redacted = sanitize_error_message(message, credentials=[key] if key else ())
    return str(sanitize_payload(redacted))[:500]


def _extract_video_url(payload: dict) -> str:
    for key in ("video_url", "url"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for container_key in ("data", "output", "artifacts"):
        items = payload.get(container_key)
        if isinstance(items, dict):
            nested = _extract_video_url(items)
            if nested:
                return nested
        elif isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    val = item.get("url") or item.get("video_url")
                    if isinstance(val, str) and val.strip():
                        return val.strip()
    return ""


def _extract_base64_video(payload: dict) -> str:
    for key in ("video", "b64_json", "base64"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for container_key in ("data", "artifacts"):
        items = payload.get(container_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    for key in ("video", "b64_json", "base64"):
                        val = item.get(key)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
    return ""


def _save_base64_video(b64_data: str, output_dir: str, task_id: str) -> tuple[Path, float, int, int]:
    generation_progress.verifying()
    raw = b64_data.split(",", 1)[1] if b64_data.startswith("data:") and "," in b64_data else b64_data
    try:
        video_bytes = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise NvidiaNimVideoError("NVIDIA NIM returned invalid base64 video payload", task_id) from exc
    if not video_bytes:
        raise NvidiaNimVideoError("NVIDIA NIM returned an empty video payload", task_id)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    destination = Path(output_dir) / f"{PROVIDER}-{task_id[:24]}.mp4"
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".part", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(video_bytes)
        material_upload._validate_video(str(staged))
        from moviepy import VideoFileClip

        with VideoFileClip(str(staged)) as clip:
            duration = float(clip.duration)
            width, height = clip.size
            if not math.isfinite(duration) or duration < 1:
                raise NvidiaNimVideoError("Generated video is shorter than one second", task_id)
        staged.replace(destination)
        return destination, duration, width, height
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _extract_task_id(body: dict, headers: Mapping) -> str:
    data = _object(body.get("data"))
    for candidate in (
        body.get("task_id"),
        body.get("id"),
        body.get("taskId"),
        body.get("req_id"),
        data.get("task_id"),
        data.get("id"),
        data.get("taskId"),
        headers.get("nvcf-reqid"),
        headers.get("NVCF-REQID"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _wait(task_id: str, task_url: str, headers: dict[str, str], settings: VideoSettings) -> dict:
    deadline = time.monotonic() + settings.run_timeout
    failures = 0
    previous_status = ""
    generation_progress.remote(PROVIDER, task_id)
    while (remaining := deadline - time.monotonic()) > 0:
        timeout = min(30.0, max(1.0, remaining / 2))
        try:
            with _request("GET", task_url, headers=headers, timeout=(timeout, timeout)) as response:
                status_code, body = response.status_code, _json(response)
        except requests.RequestException:
            status_code, body = 503, {}

        if status_code in {408, 429, 500, 502, 503, 504}:
            failures += 1
            generation_progress.remote(PROVIDER, task_id, retrying=True)
            if failures > 5:
                raise NvidiaNimVideoError(
                    f"NVIDIA NIM polling failed (HTTP {status_code})", task_id
                )
        elif status_code not in {200, 202}:
            raise NvidiaNimVideoError(
                f"NVIDIA NIM task status unavailable: HTTP {status_code} {_details(body, settings.key)}",
                task_id,
            )
        else:
            failures = 0
            task = _object(body.get("data")) or body
            raw_status = task.get("status") or body.get("status")
            if raw_status is None and (_extract_video_url(task) or _extract_base64_video(task)):
                return task
            status = str(raw_status or ("running" if status_code == 202 else "")).strip().lower()
            if not status or status not in _TASK_PROGRESS:
                raise NvidiaNimVideoError("NVIDIA NIM returned an unknown task status", task_id)
            generation_progress.remote(PROVIDER, task_id, _TASK_PROGRESS[status])
            if status != previous_status:
                logger.info(f"NVIDIA NIM video task: id={task_id}, status={status}")
                previous_status = status
            if status in _TERMINAL_FAILURE:
                raise NvidiaNimVideoError(
                    f"NVIDIA NIM video task failed: {_details(task, settings.key)}", task_id
                )
            if status in _TERMINAL_SUCCESS:
                return task
        time.sleep(min(settings.poll_interval, max(deadline - time.monotonic(), 0.0)))
    raise NvidiaNimVideoError("NVIDIA NIM video task exceeded the local wait timeout", task_id)


def _download_request_factory(allowed_schemes: set[str]):
    def _download_request(method: str, url: str, **kwargs):
        parts = urlsplit(url)
        if (
            parts.scheme not in allowed_schemes
            or not parts.hostname
            or parts.username
            or parts.password
        ):
            raise ValueError("NVIDIA NIM returned an invalid video URL")
        return _request(method, url, **kwargs)

    return _download_request


def generate_video(
    *, search_term, video_aspect, output_dir, settings: VideoSettings
) -> MaterialInfo:
    prompt = prepare_prompt(settings.model, search_term, enrich=settings.enrich_prompts)
    aspect = validate_aspect(settings.model, video_aspect)
    profile = MODELS.get(settings.model)
    create_url = f"{settings.base_url}/videos/generations"
    headers = {"Authorization": f"Bearer {settings.key}"}
    payload = {
        "model": settings.model,
        "prompt": prompt,
        "aspect_ratio": aspect.value,
    }
    if profile is not None:
        payload["duration"] = profile.seconds

    generation_progress.submitting(PROVIDER)
    try:
        with _request(
            "POST", create_url, json=payload, headers=headers, timeout=(15, 60)
        ) as response:
            status_code = response.status_code
            resp_headers = response.headers
            body = _json(response)
    except requests.RequestException as exc:
        detail = sanitize_error_message(str(exc), credentials=[settings.key])
        raise NvidiaNimVideoError(
            f"NVIDIA NIM video submission failed: {detail}"
        ) from None

    detail = _details(body, settings.key)
    if status_code >= 500 or 300 <= status_code < 400 or status_code == 408:
        raise NvidiaNimVideoError(
            f"NVIDIA NIM video submission unconfirmed: HTTP {status_code} {detail}"
        )
    if status_code not in {200, 201, 202}:
        raise NvidiaNimVideoError(
            f"NVIDIA NIM video request rejected: HTTP {status_code} {detail}"
        )

    task_id = _extract_task_id(body, resp_headers) or "nim-inline"
    if not re.fullmatch(r"[A-Za-z0-9._:-]+", task_id) or settings.key in task_id:
        raise NvidiaNimVideoError("NVIDIA NIM returned an invalid task ID")

    task = _object(body.get("data")) or body
    video_url = _extract_video_url(task) or _extract_video_url(body)
    b64_video = _extract_base64_video(task) or _extract_base64_video(body)
    if not video_url and not b64_video:
        if task_id == "nim-inline":
            raise NvidiaNimVideoError("NVIDIA NIM accepted the request without a task ID or video output")
        task = _wait(task_id, f"{create_url}/{task_id}", headers, settings)
        video_url = _extract_video_url(task)
        b64_video = _extract_base64_video(task)

    if b64_video and not video_url:
        path, duration, width, height = _save_base64_video(b64_video, output_dir, task_id)
    else:
        if not video_url:
            raise NvidiaNimVideoError("NVIDIA NIM completed without a downloadable video", task_id)
        resolved_url = urljoin(f"{settings.base_url}/", video_url)
        allowed_schemes = {"https", "http"} if settings.base_url.startswith("http://") else {"https"}
        try:
            path, duration, width, height = download_content(
                _download_request_factory(allowed_schemes),
                provider=PROVIDER,
                task_id=task_id,
                url=resolved_url,
                headers={},
                output_dir=output_dir,
            )
        except Exception as exc:
            raise NvidiaNimVideoError(
                f"NVIDIA NIM video download or validation failed ({type(exc).__name__})",
                task_id,
            ) from None

    return MaterialInfo(
        provider=PROVIDER,
        url=str(path),
        duration=duration,
        source_info={
            "provider": PROVIDER,
            "search_term": prompt,
            "asset_id": task_id,
            "rendition": {"id": settings.model, "width": width, "height": height},
        },
    )
