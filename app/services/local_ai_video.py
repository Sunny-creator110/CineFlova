"""Local GPU text-to-video HTTP sidecar client (Wan2.2 / LTX-Video)."""

import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import requests
from loguru import logger

from app.config import config
from app.models.schema import MaterialInfo, VideoAspect
from app.providers.llm.transport import sanitize_error_message
from app.services import generation_progress
from app.services.video_task_download import (
    DEFAULT_VIDEO_PROMPT_TEMPLATE,
    bounded_seconds,
    download_content,
    prepare_video_prompt,
    validate_http_base_url,
)
from app.utils.request_logging import sanitize_payload, trace_http_call

PROVIDER = "local_ai_video"
DEFAULT_BASE_URL = "http://127.0.0.1:8188"
DEFAULT_MODEL = "ltx-video"
MAX_PROMPT_LENGTH = 4000
DEFAULT_PROMPT_TEMPLATE = DEFAULT_VIDEO_PROMPT_TEMPLATE

MODELS = {
    "ltx-video": "LTX-Video (Lightricks/LTX-Video)",
    "wan2.2": "Wan2.2-T2V (Wan-AI/Wan2.2-T2V-A14B-Diffusers)",
    "wan2.1-1.3b": "Wan2.1-T2V 1.3B (Fast 8-12 GB VRAM)",
}

_TASK_PROGRESS = {
    "queued": "queued",
    "running": "running",
    "done": "success",
    "failed": "failed",
}


class LocalAIVideoError(RuntimeError):
    def __init__(self, message: str, task_id: str = ""):
        super().__init__(message)
        self.task_id = task_id


@dataclass(frozen=True)
class VideoSettings:
    base_url: str
    model: str
    poll_interval: float
    run_timeout: float
    enrich_prompts: bool = False


def configured_base_url(settings: Mapping | None = None) -> str:
    values = config.app if settings is None else settings
    raw = str(values.get("local_ai_video_base_url") or "").strip().rstrip("/")
    return raw or DEFAULT_BASE_URL


def configured_model(settings: Mapping | None = None) -> str:
    values = config.app if settings is None else settings
    return str(values.get("local_ai_video_model") or "").strip() or DEFAULT_MODEL


def is_configured(settings: Mapping | None = None) -> bool:
    """Offline readiness check: requires an explicit endpoint or model setting."""
    values = config.app if settings is None else settings
    has_explicit = bool(
        str(values.get("local_ai_video_base_url") or "").strip()
        or str(values.get("local_ai_video_model") or "").strip()
    )
    if not has_explicit:
        return False
    try:
        validate_http_base_url(
            configured_base_url(values),
            error_cls=LocalAIVideoError,
            label="Local AI video",
        )
    except LocalAIVideoError:
        return False
    return True


def video_settings(settings: Mapping | None = None) -> VideoSettings:
    values = config.app if settings is None else settings
    base_url = validate_http_base_url(
        configured_base_url(values),
        error_cls=LocalAIVideoError,
        label="Local AI video",
    )
    model = configured_model(values)
    enrich = bool(values.get("local_ai_video_enrich_prompts", False))
    return VideoSettings(
        base_url=base_url,
        model=model,
        poll_interval=bounded_seconds(values, "local_ai_video_poll_interval", 3, 1, 60),
        run_timeout=bounded_seconds(values, "local_ai_video_run_timeout", 1800, 30, 7200),
        enrich_prompts=enrich,
    )


def validate_aspect(video_aspect) -> VideoAspect:
    try:
        return VideoAspect(video_aspect)
    except ValueError:
        raise LocalAIVideoError(
            "Local AI video requires an aspect ratio of 16:9, 9:16 or 1:1"
        ) from None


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
        error_cls=LocalAIVideoError,
        label="Local AI",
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


def health_check(settings: VideoSettings | None = None, *, timeout: float = 5.0) -> dict:
    """Verify the sidecar server responds on /health before Stage 1 runs."""
    cfg = settings or video_settings()
    url = f"{cfg.base_url}/health"
    try:
        with _request("GET", url, timeout=(min(3.0, timeout), timeout)) as response:
            status_code = response.status_code
            body = _json(response)
    except requests.RequestException as exc:
        detail = sanitize_error_message(str(exc))
        raise LocalAIVideoError(
            f"Local AI video server is unreachable at {cfg.base_url} ({detail}). "
            "Start contrib/local-video-server/server.py or update local_ai_video_base_url."
        ) from None
    if status_code != 200:
        raise LocalAIVideoError(
            f"Local AI video server health check failed at {url}: HTTP {status_code}"
        )
    return body


def _wait(job_id: str, status_url: str, settings: VideoSettings) -> dict:
    deadline = time.monotonic() + settings.run_timeout
    failures = 0
    previous_status = ""
    generation_progress.remote(PROVIDER, job_id)
    while (remaining := deadline - time.monotonic()) > 0:
        timeout = min(30.0, max(1.0, remaining / 2))
        try:
            with _request("GET", status_url, timeout=(timeout, timeout)) as response:
                status_code, body = response.status_code, _json(response)
        except requests.RequestException:
            status_code, body = 503, {}

        if status_code in {408, 429, 500, 502, 503, 504}:
            failures += 1
            generation_progress.remote(PROVIDER, job_id, retrying=True)
            if failures > 5:
                raise LocalAIVideoError(
                    f"Local AI video polling failed (HTTP {status_code})", job_id
                )
        elif status_code != 200:
            detail = sanitize_payload(str(body.get("detail") or body.get("error") or ""))[:500]
            raise LocalAIVideoError(
                f"Local AI video status unavailable: HTTP {status_code} {detail}".strip(),
                job_id,
            )
        else:
            failures = 0
            status = str(body.get("status") or "").strip().lower()
            if status not in _TASK_PROGRESS:
                raise LocalAIVideoError("Local AI video server returned an unknown job status", job_id)
            generation_progress.remote(PROVIDER, job_id, _TASK_PROGRESS[status])
            if status != previous_status:
                logger.info(f"Local AI video job: id={job_id}, status={status}")
                previous_status = status
            if status == "failed":
                err = str(body.get("error") or "Local AI video generation failed").strip()
                raise LocalAIVideoError(err[:500], job_id)
            if status == "done":
                return body
        time.sleep(min(settings.poll_interval, max(deadline - time.monotonic(), 0.0)))
    raise LocalAIVideoError("Local AI video job exceeded the local wait timeout", job_id)


def _download_request(method: str, url: str, **kwargs):
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
    ):
        raise ValueError("Local AI video server returned an invalid video URL")
    return _request(method, url, **kwargs)


def generate_video(
    *,
    search_term,
    video_aspect,
    output_dir,
    settings: VideoSettings,
    duration_seconds: int = 5,
) -> MaterialInfo:
    prompt = prepare_prompt(settings.model, search_term, enrich=settings.enrich_prompts)
    aspect = validate_aspect(video_aspect)
    try:
        duration = max(1, int(duration_seconds or 5))
    except (TypeError, ValueError, OverflowError):
        duration = 5

    payload = {
        "prompt": prompt,
        "aspect_ratio": aspect.value,
        "duration_seconds": duration,
        "model": settings.model,
    }
    generation_progress.submitting(PROVIDER)
    try:
        with _request(
            "POST", f"{settings.base_url}/generate", json=payload, timeout=(15, 60)
        ) as response:
            status_code, body = response.status_code, _json(response)
    except requests.RequestException as exc:
        detail = sanitize_error_message(str(exc))
        raise LocalAIVideoError(f"Local AI video submission failed: {detail}") from None

    if status_code not in {200, 201, 202}:
        detail = sanitize_payload(str(body.get("detail") or body.get("error") or ""))[:500]
        raise LocalAIVideoError(
            f"Local AI video request rejected: HTTP {status_code} {detail}".strip()
        )

    job_id = body.get("job_id")
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", job_id):
        raise LocalAIVideoError("Local AI video server returned an invalid job ID")

    status_body = _wait(job_id, f"{settings.base_url}/status/{job_id}", settings)
    raw_url = str(status_body.get("video_url") or "").strip()
    if not raw_url:
        raise LocalAIVideoError("Local AI video job completed without a video_url", job_id)
    resolved_url = urljoin(f"{settings.base_url}/", raw_url)

    try:
        path, measured_duration, width, height = download_content(
            _download_request,
            provider=PROVIDER,
            task_id=job_id,
            url=resolved_url,
            headers={},
            output_dir=output_dir,
        )
    except Exception as exc:
        raise LocalAIVideoError(
            f"Local AI video download or validation failed ({type(exc).__name__})",
            job_id,
        ) from None

    return MaterialInfo(
        provider=PROVIDER,
        url=str(path),
        duration=measured_duration,
        source_info={
            "provider": PROVIDER,
            "search_term": prompt,
            "asset_id": job_id,
            "rendition": {"id": settings.model, "width": width, "height": height},
        },
    )
