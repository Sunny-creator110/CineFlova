"""Free AI image generation providers (Cloudflare Workers AI and Pollinations)."""

import base64
import hashlib
import io
import os
import re
import time
import uuid
import warnings
from typing import Any, List
from urllib.parse import quote

from PIL import Image, UnidentifiedImageError
import requests
from loguru import logger

from app.config import config
from app.models.schema import ImageStyle, MaterialInfo, VideoAspect
from app.providers.material.common import _get_tls_verify, _redact_request_error, _redact_secret
from app.providers.material.image import OpenAIImagePaidResultError
from app.services import generation_progress
from app.utils import utils
from app.utils.request_logging import trace_http_call


CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4"
CLOUDFLARE_DEFAULT_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_DEFAULT_STEPS = 4
POLLINATIONS_IMAGE_URL_PREFIX = "https://image.pollinations.ai/prompt"
POLLINATIONS_DEFAULT_IMAGE_MODEL = "flux"

MAX_FREE_IMAGES_PER_VIDEO = 10
DEFAULT_IMAGE_STYLE_SUFFIX = (
    "cinematic editorial photography, rich atmospheric lighting, "
    "cohesive color grading, crisp visual detail, no text, no watermark"
)
IMAGE_STYLE_PRESETS = {
    ImageStyle.realistic.value: DEFAULT_IMAGE_STYLE_SUFFIX,
    ImageStyle.cartoon.value: (
        "vibrant 2D cartoon illustration, clean bold outlines, expressive shapes, "
        "cel-shaded lighting, cohesive color palette, no text, no watermark"
    ),
    ImageStyle.storybook_painting.value: (
        "warm storybook gouache and watercolor painting, soft painterly brushstrokes, "
        "rich atmospheric lighting, cohesive color palette, no text, no watermark"
    ),
}
_ASPECT_STYLE_CUES = {
    VideoAspect.portrait: "vertical 9:16 portrait framing",
    VideoAspect.landscape: "widescreen 16:9 landscape framing",
    VideoAspect.square: "square 1:1 balanced framing",
}
_POLLINATIONS_DIMENSIONS = {
    VideoAspect.portrait: (576, 1024),
    VideoAspect.landscape: (1024, 576),
    VideoAspect.square: (1024, 1024),
}
_TARGET_RATIOS = {
    VideoAspect.portrait: 9.0 / 16.0,
    VideoAspect.landscape: 16.0 / 9.0,
    VideoAspect.square: 1.0,
}

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_CLOUDFLARE_BACKOFF_SECONDS = (2.0, 5.0, 10.0)
_POLLINATIONS_BACKOFF_SECONDS = (2.0, 5.0)
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_IMAGE_PIXELS = 50_000_000


class FreeImageError(OpenAIImagePaidResultError):
    """Readable failure raised when a free AI image provider cannot complete generation."""


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def get_cloudflare_account_id(
    app_config: dict | None = None, environ: dict | None = None
) -> str:
    settings = config.snapshot_config_with_pending(config.app) if app_config is None else app_config
    env = os.environ if environ is None else environ
    return _text(settings.get("cloudflare_account_id")) or _text(env.get("CLOUDFLARE_ACCOUNT_ID"))


def get_cloudflare_api_token(
    app_config: dict | None = None, environ: dict | None = None
) -> str:
    settings = config.snapshot_config_with_pending(config.app) if app_config is None else app_config
    env = os.environ if environ is None else environ
    return _text(settings.get("cloudflare_api_token")) or _text(env.get("CLOUDFLARE_API_TOKEN"))


def is_cloudflare_image_enabled(
    app_config: dict | None = None, environ: dict | None = None
) -> bool:
    return bool(
        get_cloudflare_account_id(app_config, environ)
        and get_cloudflare_api_token(app_config, environ)
    )


def is_pollinations_image_enabled(app_config: dict | None = None) -> bool:
    """Pollinations public endpoint requires no API key."""
    return True


def get_cloudflare_model(app_config: dict | None = None) -> str:
    settings = config.snapshot_config_with_pending(config.app) if app_config is None else app_config
    return _text(settings.get("cloudflare_image_model")) or CLOUDFLARE_DEFAULT_IMAGE_MODEL


def get_pollinations_model(app_config: dict | None = None) -> str:
    settings = config.snapshot_config_with_pending(config.app) if app_config is None else app_config
    return _text(settings.get("pollinations_image_model")) or POLLINATIONS_DEFAULT_IMAGE_MODEL


def segment_script_for_images(
    video_script: str, max_scenes: int = MAX_FREE_IMAGES_PER_VIDEO
) -> list[str]:
    """Split a narration script into up to `max_scenes` evenly covered segments."""
    cap = max(1, min(int(max_scenes or MAX_FREE_IMAGES_PER_VIDEO), 12))
    cleaned = utils.remove_pause_tags(video_script or "").strip()
    if not cleaned:
        return []

    raw_parts = [
        part.strip(" \t\r\n-*#")
        for part in re.split(r"(?<=[।॥.!?。！？])\s+|\n+", cleaned)
    ]
    segments = [
        part
        for part in raw_parts
        if part and re.sub(r"[\W_]+", "", part, flags=re.UNICODE)
    ]
    if not segments:
        segments = [cleaned]

    if len(segments) <= cap:
        return segments

    # Merge adjacent sentences evenly so the video covers opening -> body -> ending in <= cap images.
    merged: list[str] = []
    total = len(segments)
    for idx in range(cap):
        start = (idx * total) // cap
        end = ((idx + 1) * total) // cap
        chunk = " ".join(segments[start:end]).strip()
        if chunk:
            merged.append(chunk)
    return merged[:cap]


def normalize_image_style(value: Any = None) -> ImageStyle:
    """Return a validated ImageStyle enum, defaulting cleanly to Realistic."""
    if isinstance(value, ImageStyle):
        return value
    cleaned = str(value or "").strip().lower().replace(" ", "_")
    if not cleaned:
        return ImageStyle.realistic
    try:
        return ImageStyle(cleaned)
    except ValueError:
        return ImageStyle.realistic


def resolve_image_style_phrase(
    image_style: ImageStyle | str | None = None,
    *,
    custom_style_suffix: str = "",
) -> str:
    """Return the fixed English style phrase for the chosen look plus optional suffix."""
    preset = IMAGE_STYLE_PRESETS[normalize_image_style(image_style).value]
    extra = _text(custom_style_suffix)
    if not extra or extra == preset:
        return preset
    return f"{preset}, {extra}"


def build_consistent_image_prompt(
    scene_text: str,
    video_aspect: VideoAspect = VideoAspect.portrait,
    *,
    style_suffix: str = "",
    image_style: ImageStyle | str = ImageStyle.realistic,
) -> str:
    """Append consistent visual style & aspect framing while preserving style suffix."""
    aspect = VideoAspect(video_aspect)
    base = re.sub(r"\s+", " ", str(scene_text or "").strip()).rstrip(" ,.")
    if not base:
        base = "cinematic scenic landscape"

    custom_suffix = (
        style_suffix.strip()
        or _text(config.snapshot_config_with_pending(config.app).get("free_image_style_suffix"))
    )
    chosen_style = resolve_image_style_phrase(image_style, custom_style_suffix=custom_suffix)
    framing = _ASPECT_STYLE_CUES.get(aspect, "vertical 9:16 portrait framing")

    suffix_parts = []
    lowered = base.lower()
    if framing.split()[0] not in lowered and aspect.value not in lowered:
        suffix_parts.append(framing)
    if chosen_style.lower() not in lowered:
        suffix_parts.append(chosen_style)

    tail = ", ".join(suffix_parts)
    if not tail:
        return base[:1900].strip()

    budget = max(80, 1900 - len(tail) - 2)
    if len(base) > budget:
        base = base[:budget].rsplit(" ", 1)[0].strip() or base[:budget].strip()
    return f"{base}, {tail}"


def pollinations_dimensions(video_aspect: VideoAspect = VideoAspect.portrait) -> tuple[int, int]:
    return _POLLINATIONS_DIMENSIONS.get(VideoAspect(video_aspect), (576, 1024))


def _fit_and_encode_png(image_bytes: bytes, video_aspect: VideoAspect) -> tuple[bytes, int, int]:
    """Decode generated bytes, center-crop cleanly to `video_aspect` if needed, and save PNG."""
    if len(image_bytes) > _MAX_IMAGE_BYTES:
        raise ValueError("generated image exceeds 25 MB limit")

    img = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(image_bytes))
            if img.width * img.height > _MAX_IMAGE_PIXELS:
                raise ValueError("generated image exceeds 50 million pixel limit")
            img.load()
    except (
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
    ) as exc:
        if img is not None:
            img.close()
        raise ValueError(f"invalid image payload ({type(exc).__name__}): {exc}") from exc

    with img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        target_ratio = _TARGET_RATIOS.get(VideoAspect(video_aspect), 9.0 / 16.0)
        w, h = img.size
        if w > 0 and h > 0:
            current_ratio = w / h
            if abs(current_ratio - target_ratio) > 0.05:
                if current_ratio > target_ratio:
                    new_w = max(int(round(h * target_ratio)), 1)
                    left = (w - new_w) // 2
                    img = img.crop((left, 0, left + new_w, h))
                else:
                    new_h = max(int(round(w / target_ratio)), 1)
                    top = (h - new_h) // 2
                    img = img.crop((0, top, w, top + new_h))
        out = io.BytesIO()
        img.save(out, format="PNG")
        return out.getvalue(), img.width, img.height


def _prompt_cache_path(
    provider: str, model: str, video_aspect: VideoAspect, prompt: str
) -> str:
    cache_root = utils.storage_dir(os.path.join("cache_images", provider), create=True)
    digest = hashlib.sha256(
        f"{provider}|{model}|{VideoAspect(video_aspect).value}|{prompt}".encode("utf-8")
    ).hexdigest()
    return os.path.join(cache_root, f"{digest}.png")


def _try_load_cached_png(cache_path: str, save_dir: str, provider: str) -> tuple[str, int, int] | None:
    if not os.path.isfile(cache_path) or os.path.getsize(cache_path) <= 0:
        return None
    try:
        with Image.open(cache_path) as cached:
            cached.load()
            width, height = cached.size
        target_dir = save_dir or utils.storage_dir("cache_images", create=True)
        os.makedirs(target_dir, exist_ok=True)
        dest_path = os.path.join(target_dir, f"{provider}-{uuid.uuid4().hex[:12]}.png")
        with open(cache_path, "rb") as src, open(dest_path, "wb") as dst:
            dst.write(src.read())
        return dest_path, width, height
    except Exception:
        return None


def _write_material_png(
    png_bytes: bytes, cache_path: str, save_dir: str, provider: str
) -> str:
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp_cache = f"{cache_path}.{uuid.uuid4().hex[:8]}.tmp"
        with open(tmp_cache, "wb") as f:
            f.write(png_bytes)
        os.replace(tmp_cache, cache_path)
    except OSError as exc:
        logger.debug(f"could not update image prompt cache ({exc})")

    target_dir = save_dir or utils.storage_dir("cache_images", create=True)
    os.makedirs(target_dir, exist_ok=True)
    dest_path = os.path.join(target_dir, f"{provider}-{uuid.uuid4().hex[:12]}.png")
    with open(dest_path, "wb") as f:
        f.write(png_bytes)
    return dest_path


def _parse_cloudflare_error(response: Any, account_id: str, api_token: str) -> str:
    detail = ""
    try:
        body = response.json()
        if isinstance(body, dict):
            errors = body.get("errors")
            if isinstance(errors, list) and errors:
                first = errors[0]
                if isinstance(first, dict):
                    code = first.get("code")
                    msg = first.get("message")
                    detail = f"[{code}] {msg}" if code and msg else str(msg or first)
            elif body.get("message"):
                detail = str(body["message"])
    except Exception:
        detail = ""
    if not detail:
        detail = str(getattr(response, "text", "") or "")[:240]
    detail = _redact_secret(detail, api_token)
    detail = _redact_secret(detail, account_id)
    return detail.strip() or f"HTTP {getattr(response, 'status_code', 'unknown')}"


def _cloudflare_error_message(status: int, detail: str) -> str:
    if status in (401, 403):
        return (
            "Cloudflare Workers AI rejected your credentials (invalid Account ID or API Token). "
            f"Check Settings -> Material Source -> Cloudflare Workers AI. Detail: {detail}"
        )
    if status == 429:
        return (
            "Cloudflare Workers AI daily free quota or rate limit exceeded (HTTP 429). "
            f"Try again later or switch Material Source to Pollinations (no key). Detail: {detail}"
        )
    if status in (400, 404):
        return (
            f"Cloudflare Workers AI request error (HTTP {status} — verify Account ID and model): {detail}"
        )
    return f"Cloudflare Workers AI failed (HTTP {status}): {detail}"


def generate_images_cloudflare(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
    save_dir: str = "",
    *,
    image_style: ImageStyle | str = ImageStyle.realistic,
    sleep_fn=time.sleep,
) -> List[MaterialInfo]:
    """Generate one image via Cloudflare Workers AI Flux.1 Schnell REST API."""
    aspect = VideoAspect(video_aspect)
    style = normalize_image_style(image_style)
    clip_duration = max(int(minimum_duration or 3), 1)
    account_id = get_cloudflare_account_id()
    api_token = get_cloudflare_api_token()
    if not account_id or not api_token:
        raise FreeImageError(
            "Cloudflare Account ID and API Token are required. Configure them in Settings "
            "or set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."
        )

    model = get_cloudflare_model()
    settings = config.snapshot_config_with_pending(config.app)
    raw_steps = settings.get("cloudflare_image_steps", CLOUDFLARE_DEFAULT_STEPS)
    try:
        steps = max(1, min(8, int(raw_steps)))
    except (TypeError, ValueError):
        steps = CLOUDFLARE_DEFAULT_STEPS

    style_suffix = _text(settings.get("cloudflare_image_style"))
    prompt = build_consistent_image_prompt(
        search_term,
        aspect,
        style_suffix=style_suffix,
        image_style=style,
    )
    cache_path = _prompt_cache_path("cloudflare_image", model, aspect, prompt)
    cached = _try_load_cached_png(cache_path, save_dir, "cloudflare_image")
    if cached is not None:
        dest_path, width, height = cached
        logger.info(f"cloudflare_image cache hit: prompt={prompt[:60]!r}")
        return [
            MaterialInfo(
                provider="cloudflare_image",
                url=dest_path,
                duration=clip_duration,
                source_info={
                    "provider": "cloudflare_image",
                    "search_term": search_term,
                    "rendition": {"id": "cache", "width": width, "height": height},
                },
            )
        ]

    endpoint = f"{CLOUDFLARE_API_BASE}/accounts/{account_id}/ai/run/{model.lstrip('/')}"
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": steps}

    generation_progress.submitting("cloudflare_image")
    max_attempts = len(_CLOUDFLARE_BACKOFF_SECONDS) + 1
    last_error = "Cloudflare Workers AI request failed"

    for attempt in range(max_attempts):
        response = None
        try:
            response = trace_http_call(
                "POST",
                requests.post,
                endpoint,
                json=payload,
                headers=headers,
                proxies=config.proxy,
                verify=_get_tls_verify(),
                timeout=(15, 90),
                allow_redirects=False,
            )
            status = int(getattr(response, "status_code", 200) or 200)
            if status in (401, 403, 400, 404):
                detail = _parse_cloudflare_error(response, account_id, api_token)
                raise FreeImageError(_cloudflare_error_message(status, detail))

            if status in _RETRYABLE_STATUS_CODES:
                detail = _parse_cloudflare_error(response, account_id, api_token)
                last_error = _cloudflare_error_message(status, detail)
                if attempt < max_attempts - 1:
                    delay = _CLOUDFLARE_BACKOFF_SECONDS[attempt]
                    logger.warning(f"cloudflare_image HTTP {status}; retrying in {delay:.1f}s")
                    sleep_fn(delay)
                    continue
                raise FreeImageError(last_error)

            if status >= 400:
                detail = _parse_cloudflare_error(response, account_id, api_token)
                raise FreeImageError(_cloudflare_error_message(status, detail))

            content_type = str(response.headers.get("Content-Type", "")).lower()
            if content_type.startswith("image/"):
                raw_bytes = response.content
            else:
                body = response.json()
                if isinstance(body, dict) and body.get("success") is False:
                    detail = _parse_cloudflare_error(response, account_id, api_token)
                    raise FreeImageError(_cloudflare_error_message(400, detail))
                result = body.get("result") if isinstance(body, dict) else None
                b64_image = result.get("image") if isinstance(result, dict) else None
                if not isinstance(b64_image, str) or not b64_image.strip():
                    raise FreeImageError(
                        "Cloudflare Workers AI response did not contain result.image base64 data."
                    )
                raw_bytes = base64.b64decode(b64_image)

            png_bytes, width, height = _fit_and_encode_png(raw_bytes, aspect)
            dest_path = _write_material_png(png_bytes, cache_path, save_dir, "cloudflare_image")
            logger.success(
                f"cloudflare_image generated ({width}x{height}): prompt={prompt[:60]!r}"
            )
            return [
                MaterialInfo(
                    provider="cloudflare_image",
                    url=dest_path,
                    duration=clip_duration,
                    source_info={
                        "provider": "cloudflare_image",
                        "search_term": search_term,
                        "rendition": {"id": model, "width": width, "height": height},
                    },
                )
            ]
        except FreeImageError:
            raise
        except requests.exceptions.RequestException as exc:
            sanitized = _redact_secret(_redact_request_error(exc, api_token, account_id), account_id)
            last_error = f"Cloudflare Workers AI network error ({type(exc).__name__}): {sanitized}"
            if attempt < max_attempts - 1:
                delay = _CLOUDFLARE_BACKOFF_SECONDS[attempt]
                logger.warning(f"{last_error}; retrying in {delay:.1f}s")
                sleep_fn(delay)
                continue
            raise FreeImageError(last_error) from None
        except Exception as exc:
            sanitized = _redact_secret(str(exc), api_token)
            raise FreeImageError(f"Cloudflare Workers AI image error: {sanitized}") from None
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    raise FreeImageError(last_error)


def generate_images_pollinations(
    search_term: str,
    minimum_duration: int,
    video_aspect: VideoAspect = VideoAspect.portrait,
    save_dir: str = "",
    *,
    image_style: ImageStyle | str = ImageStyle.realistic,
    sleep_fn=time.sleep,
) -> List[MaterialInfo]:
    """Generate one image via Pollinations public GET endpoint (best-effort, no API key)."""
    aspect = VideoAspect(video_aspect)
    style = normalize_image_style(image_style)
    clip_duration = max(int(minimum_duration or 3), 1)
    settings = config.snapshot_config_with_pending(config.app)
    model = get_pollinations_model(settings)
    style_suffix = _text(settings.get("pollinations_image_style"))
    prompt = build_consistent_image_prompt(
        search_term,
        aspect,
        style_suffix=style_suffix,
        image_style=style,
    )
    width_req, height_req = pollinations_dimensions(aspect)

    cache_path = _prompt_cache_path("pollinations_image", model, aspect, prompt)
    cached = _try_load_cached_png(cache_path, save_dir, "pollinations_image")
    if cached is not None:
        dest_path, width, height = cached
        logger.info(f"pollinations_image cache hit: prompt={prompt[:60]!r}")
        return [
            MaterialInfo(
                provider="pollinations_image",
                url=dest_path,
                duration=clip_duration,
                source_info={
                    "provider": "pollinations_image",
                    "search_term": search_term,
                    "rendition": {"id": "cache", "width": width, "height": height},
                },
            )
        ]

    # Stable per-prompt integer seed improves visual repeatability across runs.
    seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "big") % 1_000_000_000
    encoded_prompt = quote(prompt, safe="")
    url = (
        f"{POLLINATIONS_IMAGE_URL_PREFIX}/{encoded_prompt}"
        f"?width={width_req}&height={height_req}&model={quote(model, safe='')}"
        f"&nologo=true&seed={seed}"
    )

    generation_progress.submitting("pollinations_image")
    max_attempts = len(_POLLINATIONS_BACKOFF_SECONDS) + 1
    last_error = "Pollinations image service did not return a usable image"

    for attempt in range(max_attempts):
        response = None
        try:
            response = trace_http_call(
                "GET",
                requests.get,
                url,
                headers={"User-Agent": "CineFlova/1.0 (MoneyPrinterTurbo)"},
                proxies=config.proxy,
                verify=_get_tls_verify(),
                timeout=(15, 60),
                allow_redirects=True,
            )
            status = int(getattr(response, "status_code", 200) or 200)
            if status in _RETRYABLE_STATUS_CODES:
                last_error = f"Pollinations is temporarily busy (HTTP {status})."
                if attempt < max_attempts - 1:
                    delay = _POLLINATIONS_BACKOFF_SECONDS[attempt]
                    logger.warning(f"pollinations_image HTTP {status}; retrying in {delay:.1f}s")
                    sleep_fn(delay)
                    continue
                raise FreeImageError(
                    f"{last_error} Try again shortly or switch to Cloudflare Workers AI (free)."
                )
            if status >= 400:
                raise FreeImageError(
                    f"Pollinations image request failed (HTTP {status}). "
                    "Best-effort public endpoints may rate-limit; try again or configure Cloudflare Workers AI."
                )

            raw_bytes = response.content
            if len(raw_bytes) > _MAX_IMAGE_BYTES:
                raise FreeImageError("Pollinations returned an oversized image payload.")
            png_bytes, width, height = _fit_and_encode_png(raw_bytes, aspect)
            dest_path = _write_material_png(png_bytes, cache_path, save_dir, "pollinations_image")
            logger.success(
                f"pollinations_image generated ({width}x{height}): prompt={prompt[:60]!r}"
            )
            return [
                MaterialInfo(
                    provider="pollinations_image",
                    url=dest_path,
                    duration=clip_duration,
                    source_info={
                        "provider": "pollinations_image",
                        "search_term": search_term,
                        "rendition": {"id": model, "width": width, "height": height},
                    },
                )
            ]
        except FreeImageError:
            raise
        except requests.exceptions.RequestException as exc:
            last_error = f"Pollinations connection/timeout error ({type(exc).__name__})."
            if attempt < max_attempts - 1:
                delay = _POLLINATIONS_BACKOFF_SECONDS[attempt]
                logger.warning(f"{last_error}; retrying in {delay:.1f}s")
                sleep_fn(delay)
                continue
            raise FreeImageError(
                f"{last_error} Pollinations is best-effort and may be overloaded; try again or configure Cloudflare Workers AI."
            ) from None
        except Exception as exc:
            raise FreeImageError(f"Pollinations returned invalid image data: {exc}") from None
        finally:
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass

    raise FreeImageError(last_error)
