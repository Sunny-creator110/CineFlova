"""Gnani Vachana text-to-speech synthesis, chunking, rate-limit retry and voice catalog."""

import json
import math
import os
import re
import tempfile
import time
import wave
from typing import Union

import requests
from edge_tts import SubMaker
from loguru import logger

from app.config import config
from app.providers.tts import audio as tts_audio
from app.providers.tts.registry import (
    GNANI_TTS_DEFAULT_MODEL,
    GNANI_TTS_MODELS,
    resolve_fallback_credential,
)
from app.utils import utils
from app.utils.request_logging import trace_http_call


GNANI_TTS_ENDPOINT = "https://api.vachana.ai/api/v1/tts/inference"
GNANI_DEFAULT_VOICE_V3 = "Shivani"
GNANI_DEFAULT_VOICE_V2_5 = "Nalini"
GNANI_DEFAULT_LANGUAGE = "auto"
GNANI_MAX_CHARS_PER_REQUEST = 2048
# Keep a generous safety margin below 2,048 characters to avoid length-rejection on punctuation/tags.
GNANI_SAFE_CHUNK_CHARS = 1800
_GNANI_INTER_CHUNK_DELAY_SECONDS = 1.05
_GNANI_BACKOFF_SCHEDULE_SECONDS = (1.5, 3.0, 6.0, 10.0)
_GNANI_RETRYABLE_STATUS_CODES = frozenset({429, 503})
_GNANI_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_GNANI_MAX_AUDIO_BYTES = 50 * 1024 * 1024
_GNANI_MAX_ERROR_BYTES = 8192

# Official language codes supported by Gnani Timbre TTS (Odia is excluded because Gnani does not support it).
GNANI_SUPPORTED_LANGUAGES = (
    "auto",
    "bn-IN",
    "hi-IN",
    "en-IN",
    "hi-en",
    "ta-IN",
    "te-IN",
    "kn-IN",
    "ml-IN",
    "mr-IN",
    "pa-IN",
    "gu-IN",
)

# Timbre v3.0 catalog (34 voices; every voice speaks all 10 supported Indian languages).
# Order puts widely used Indian/Bengali/Hindi narration voices first while preserving full coverage.
GNANI_TIMBRE_V3_VOICES: dict[str, tuple[str, str]] = {
    "Shivani": ("Female", "Warm, affectionate"),
    "Arko": ("Male", "Deep authoritative"),
    "Avinash": ("Male", "Calm, captivating"),
    "Chetana": ("Female", "Soft, intimate"),
    "Kalpana": ("Female", "Friendly, encouraging"),
    "Lakshmi": ("Female", "Clear, authoritative"),
    "Prakash": ("Male", "Calm, reassuring"),
    "Priyasharm": ("Female", "Warm, patient"),
    "Sohini": ("Female", "Clear, composed"),
    "Sunaina": ("Female", "Grounded, natural"),
    "Shubham": ("Male", "Bold, high-energy"),
    "Devansh": ("Male", "Soft, sincere"),
    "Yashraj": ("Male", "Smooth, magnetic"),
    "Vasudha": ("Female", "Polished, aspirational"),
    "Harshad": ("Male", "Deep, grounded"),
    "Riyaa": ("Female", "Upbeat, persuasive"),
    "Tarika": ("Female", "Soft-spoken, gentle"),
    "Anitasingh": ("Female", "Firm, empathetic"),
    "Lakshmidevi": ("Female", "Warm, patient"),
    "Rahulmehta": ("Male", "Expressive, warm"),
    "Vikramdasu": ("Male", "Energetic, persuasive"),
    "Rajeev": ("Male", "Authentic, earthy"),
    "Rajni": ("Female", "Mature, commanding"),
    "Mahendra": ("Male", "Youthful, energetic"),
    "Neelam": ("Female", "Versatile, expressive"),
    "Rakesh": ("Male", "Clean, neutral"),
    "Shruthi": ("Female", "Confident, polished"),
    "Manjunath": ("Male", "Steady, dependable"),
    "Rekha": ("Female", "Warm, relatable"),
    "Vinod": ("Male", "Mature, seasoned"),
    "Santosh": ("Male", "Fresh, unaffected"),
    "Sneha": ("Female", "Bright, articulate"),
    "Nitin": ("Male", "Measured, unhurried"),
    "Swathi": ("Female", "Modern, confident"),
}

# Timbre v2.5 catalog (42 voices; voices are strictly tied to timbre-v2.5).
GNANI_TIMBRE_V2_5_VOICES: dict[str, tuple[str, str, str]] = {
    "Nalini": ("Female", "hi-IN", "Friendly"),
    "Pranav": ("Male", "en-IN", "Friendly"),
    "Kirra": ("Female", "bn-IN", "Conversational"),
    "Dhruva": ("Male", "bn-IN", "Conversational"),
    "Ambuja": ("Female", "hi-IN", "Professional"),
    "Asmita": ("Female", "ta-IN", "Professional"),
    "Bhavna": ("Female", "hi-IN", "Friendly"),
    "Brinda": ("Female", "ta-IN", "Professional"),
    "Chitra": ("Female", "hi-IN", "Warm, empathetic"),
    "Deepak": ("Male", "hi-IN", "Professional"),
    "Devika": ("Female", "en-IN", "Professional"),
    "Falak": ("Female", "gu-IN", "Conversational"),
    "Girish": ("Male", "en-IN", "Expressive, energetic"),
    "Hemraj": ("Male", "hi-IN", "Confident, authoritative"),
    "Ishaan": ("Male", "mr-IN", "Professional"),
    "Jalaj": ("Male", "hi-IN", "Expressive, energetic"),
    "Jwala": ("Female", "hi-IN", "Friendly"),
    "Kaveri": ("Female", "en-IN", "Professional"),
    "Kavin": ("Male", "kn-IN", "Professional"),
    "Lavanya": ("Female", "te-IN", "Warm, empathetic"),
    "Lehara": ("Female", "te-IN", "Warm, empathetic"),
    "Mehuli": ("Female", "pa-IN", "Expressive, energetic"),
    "Noopur": ("Female", "ta-IN", "Friendly"),
    "Omkar": ("Male", "hi-IN", "Confident, authoritative"),
    "Poorvi": ("Female", "hi-en", "Conversational"),
    "Reshma": ("Female", "ml-IN", "Friendly"),
    "Riyaan": ("Male", "ml-IN", "Conversational"),
    "Roopesh": ("Male", "hi-IN", "Professional"),
    "Saanvi": ("Female", "kn-IN", "Expressive, energetic"),
    "Shlok": ("Male", "en-IN", "Conversational"),
    "Suhana": ("Female", "te-IN", "Warm, empathetic"),
    "Trisha": ("Female", "ta-IN", "Friendly"),
    "Trupti": ("Female", "en-IN", "Professional"),
    "Urmila": ("Female", "hi-IN", "Professional"),
    "Varuni": ("Female", "te-IN", "Conversational"),
    "Vedika": ("Female", "ta-IN", "Professional"),
    "Veera": ("Male", "gu-IN", "Friendly"),
    "Vikrant": ("Male", "hi-IN", "Conversational"),
    "Yashvi": ("Female", "hi-IN", "Warm, empathetic"),
    "Yukti": ("Female", "te-IN", "Friendly"),
    "Zahira": ("Female", "mr-IN", "Expressive, energetic"),
    "Zayan": ("Male", "pa-IN", "Warm, empathetic"),
}


def _config_text(section: dict, key: str, default: str = "") -> str:
    value = section.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else default


def get_gnani_api_key(*, gnani_section=None, app_section=None, environ=None) -> str:
    """Resolve Gnani API key from [gnani], [app].gnani_api_key, or GNANI_API_KEY."""
    sections = {
        "gnani": config.snapshot_config_with_pending(config.gnani)
        if gnani_section is None
        else gnani_section,
        "app": config.snapshot_config_with_pending(config.app)
        if app_section is None
        else app_section,
    }
    return resolve_fallback_credential(
        "gnani", sections, os.environ if environ is None else environ
    )


def get_gnani_model(*, gnani_section=None, app_section=None) -> str:
    gnani_cfg = (
        config.snapshot_config_with_pending(config.gnani)
        if gnani_section is None
        else gnani_section
    )
    app_cfg = (
        config.snapshot_config_with_pending(config.app)
        if app_section is None
        else app_section
    )
    candidate = _config_text(gnani_cfg, "model") or _config_text(app_cfg, "gnani_model")
    if candidate in GNANI_TTS_MODELS:
        return candidate
    return GNANI_TTS_DEFAULT_MODEL


def get_gnani_language(*, gnani_section=None, app_section=None) -> str:
    gnani_cfg = (
        config.snapshot_config_with_pending(config.gnani)
        if gnani_section is None
        else gnani_section
    )
    app_cfg = (
        config.snapshot_config_with_pending(config.app)
        if app_section is None
        else app_section
    )
    candidate = _config_text(gnani_cfg, "language") or _config_text(
        app_cfg, "gnani_language"
    )
    if candidate in GNANI_SUPPORTED_LANGUAGES:
        return candidate
    return GNANI_DEFAULT_LANGUAGE


def get_gnani_default_voice(*, gnani_section=None, app_section=None) -> str:
    gnani_cfg = (
        config.snapshot_config_with_pending(config.gnani)
        if gnani_section is None
        else gnani_section
    )
    app_cfg = (
        config.snapshot_config_with_pending(config.app)
        if app_section is None
        else app_section
    )
    model = get_gnani_model(gnani_section=gnani_cfg, app_section=app_cfg)
    catalog = (
        GNANI_TIMBRE_V2_5_VOICES
        if model == "timbre-v2.5"
        else GNANI_TIMBRE_V3_VOICES
    )
    candidate = _config_text(gnani_cfg, "voice") or _config_text(app_cfg, "gnani_voice")
    candidate = candidate.removeprefix("gnani:").strip()
    if candidate in catalog:
        return candidate
    return GNANI_DEFAULT_VOICE_V2_5 if model == "timbre-v2.5" else GNANI_DEFAULT_VOICE_V3


def get_gnani_voices(model: str | None = None) -> list[str]:
    """Return qualified `gnani:<Voice>` IDs valid for the active/requested model."""
    resolved_model = model if model in GNANI_TTS_MODELS else get_gnani_model()
    catalog = (
        GNANI_TIMBRE_V2_5_VOICES
        if resolved_model == "timbre-v2.5"
        else GNANI_TIMBRE_V3_VOICES
    )
    return [f"gnani:{voice_id}" for voice_id in catalog]


def describe_gnani_voice(voice_name: str) -> tuple[str, str, str, str, str]:
    """Return `(voice_id, gender, locale, model, detail)` for a Gnani voice ID."""
    voice_id = parse_gnani_voice_name(voice_name)
    if voice_id in GNANI_TIMBRE_V3_VOICES:
        gender, persona = GNANI_TIMBRE_V3_VOICES[voice_id]
        return voice_id, gender, "", "timbre-v3.0", persona
    if voice_id in GNANI_TIMBRE_V2_5_VOICES:
        gender, rec_locale, persona = GNANI_TIMBRE_V2_5_VOICES[voice_id]
        return voice_id, gender, rec_locale, "timbre-v2.5", persona
    return voice_id, "", "", "", ""


def parse_gnani_voice_name(voice_name: str) -> str:
    raw = str(voice_name or "").strip()
    if raw.startswith("gnani:"):
        tail = raw.split(":", 1)[1].strip()
        if ":" in tail:
            # Accept optional gnani:<model>:<voice> form cleanly.
            model_part, voice_part = tail.split(":", 1)
            if model_part in GNANI_TTS_MODELS and voice_part.strip():
                return voice_part.strip()
        return tail
    return raw


def normalize_gnani_speed(voice_rate: float | None, model: str) -> float:
    """Map UI speech rate onto the speeds supported by the selected Gnani model."""
    try:
        rate = float(voice_rate) if voice_rate is not None else 1.0
    except (TypeError, ValueError, OverflowError):
        rate = 1.0
    if not math.isfinite(rate) or rate <= 0:
        rate = 1.0

    if model == "timbre-v2.5":
        return round(max(0.85, min(1.15, rate)), 2)

    # timbre-v3.0 accepts only 0.8, 1.0, and 1.2; tie-break toward 1.0.
    return min((0.8, 1.0, 1.2), key=lambda candidate: (abs(candidate - rate), abs(candidate - 1.0)))


def resolve_gnani_language(text: str, configured_language: str = "") -> str:
    """Resolve explicit language or detect unambiguous Bengali/Devanagari script."""
    lang = (configured_language or "").strip()
    if lang and lang != "auto" and lang in GNANI_SUPPORTED_LANGUAGES:
        return lang

    bengali_count = sum(1 for ch in text if "\u0980" <= ch <= "\u09ff")
    devanagari_count = sum(1 for ch in text if "\u0900" <= ch <= "\u097f")
    if bengali_count > 0 and bengali_count >= devanagari_count * 2:
        return "bn-IN"
    if devanagari_count > 0 and devanagari_count > bengali_count * 2:
        return "hi-IN"
    return "auto"


def _hard_split(segment: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    remaining = segment.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut <= max_chars // 2:
            cut = max_chars
        head = remaining[:cut].strip()
        if head:
            pieces.append(head)
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def split_text_for_gnani(text: str, max_chars: int = GNANI_SAFE_CHUNK_CHARS) -> list[str]:
    """Split script into sentence-sized chunks strictly below Gnani's 2,048-char limit."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    limit = max(64, min(int(max_chars), GNANI_MAX_CHARS_PER_REQUEST))
    if len(cleaned) <= limit:
        return [cleaned]

    # Split on sentence-ending punctuation including Devanagari/Bengali danda (।, ॥) and newlines.
    raw_units = re.split(r"(?<=[।॥.!?。！？])\s+|\n+", cleaned)
    units: list[str] = []
    for unit in raw_units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) <= limit:
            units.append(unit)
        else:
            # Secondary clause split before falling back to hard slices.
            clauses = re.split(r"(?<=[,;:\u0964\u0965])\s+", unit)
            for clause in clauses:
                clause = clause.strip()
                if not clause:
                    continue
                if len(clause) <= limit:
                    units.append(clause)
                else:
                    units.extend(_hard_split(clause, limit))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= limit:
            current = f"{current} {unit}"
        else:
            chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


def _sanitize_error_text(message: str, api_key: str) -> str:
    text = str(message or "")
    if api_key:
        text = text.replace(api_key, "[REDACTED]")
    return text


def _parse_gnani_error_message(response: requests.Response, api_key: str) -> str:
    raw = ""
    try:
        chunks = bytearray()
        for chunk in response.iter_content(chunk_size=4096):
            chunks.extend(chunk[: _GNANI_MAX_ERROR_BYTES - len(chunks)])
            if len(chunks) >= _GNANI_MAX_ERROR_BYTES:
                break
        raw = bytes(chunks).decode("utf-8", errors="replace").strip()
    except requests.RequestException:
        raw = ""
    if not raw:
        return f"HTTP {response.status_code}"

    try:
        payload = json.loads(raw)
    except ValueError:
        return _sanitize_error_text(raw[:300], api_key)

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, dict):
            code = detail.get("error_code") or detail.get("type")
            msg = detail.get("message")
            if msg:
                prefix = f"[{code}] " if code else ""
                return _sanitize_error_text(f"{prefix}{msg}", api_key)
        elif isinstance(detail, str) and detail.strip():
            return _sanitize_error_text(detail.strip(), api_key)

        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            err_type = err.get("type")
            prefix = f"[{err_type}] " if err_type else ""
            return _sanitize_error_text(f"{prefix}{err['message']}", api_key)

        if isinstance(payload.get("message"), str) and payload["message"].strip():
            return _sanitize_error_text(payload["message"].strip(), api_key)

    return _sanitize_error_text(raw[:300], api_key)


def _measure_wav_duration_seconds(file_path: str) -> float:
    try:
        with wave.open(file_path, "rb") as wf:
            frame_rate = wf.getframerate()
            frames = wf.getnframes()
            if frame_rate > 0 and frames > 0:
                return float(frames) / float(frame_rate)
    except (wave.Error, EOFError, OSError):
        pass

    from moviepy.audio.io.AudioFileClip import AudioFileClip

    with AudioFileClip(file_path) as clip:
        return float(clip.duration)


def _synthesize_single_chunk(
    *,
    chunk_text: str,
    voice_id: str,
    model: str,
    language: str,
    speed: float,
    api_key: str,
    temp_wav_path: str,
    sleep_fn=time.sleep,
) -> float:
    """Call Gnani REST TTS once (with 429/503 backoff) and return measured chunk seconds."""
    headers = {
        "X-API-Key-ID": api_key,
        "Content-Type": "application/json",
    }
    payload: dict = {
        "text": chunk_text,
        "voice": voice_id,
        "model": model,
        "language": language,
        "audio_config": {
            "sample_rate": 48000,
            "container": "wav",
            "encoding": "linear_pcm",
        },
    }
    if speed != 1.0:
        payload["speed"] = speed

    max_attempts = len(_GNANI_BACKOFF_SCHEDULE_SECONDS) + 1
    for attempt in range(max_attempts):
        response = None
        try:
            response = trace_http_call(
                "POST",
                requests.post,
                GNANI_TTS_ENDPOINT,
                json=payload,
                headers=headers,
                timeout=(15, 90),
                stream=True,
                allow_redirects=False,
            )
            if 300 <= response.status_code < 400:
                raise RuntimeError("Gnani TTS returned an unexpected redirect")

            if response.status_code != 200:
                err_msg = _parse_gnani_error_message(response, api_key)
                if response.status_code in _GNANI_RETRYABLE_STATUS_CODES and attempt < max_attempts - 1:
                    delay = _GNANI_BACKOFF_SCHEDULE_SECONDS[attempt]
                    logger.warning(
                        f"Gnani TTS status {response.status_code} ({err_msg}); "
                        f"retrying in {delay:.1f}s (attempt {attempt + 1}/{max_attempts})"
                    )
                    sleep_fn(delay)
                    continue
                if response.status_code in _GNANI_NON_RETRYABLE_STATUS_CODES:
                    raise ValueError(
                        f"Gnani TTS rejected request (HTTP {response.status_code}): {err_msg}"
                    )
                raise RuntimeError(
                    f"Gnani TTS failed (HTTP {response.status_code}): {err_msg}"
                )

            audio_bytes = 0
            with open(temp_wav_path, "wb") as output:
                for data_chunk in response.iter_content(chunk_size=64 * 1024):
                    if not data_chunk:
                        continue
                    audio_bytes += len(data_chunk)
                    if audio_bytes > _GNANI_MAX_AUDIO_BYTES:
                        raise RuntimeError("Gnani TTS audio exceeded 50 MB safety limit")
                    output.write(data_chunk)

            if audio_bytes == 0:
                raise RuntimeError("Gnani TTS returned empty audio body")

            tts_audio.validate_remote_tts_audio(temp_wav_path)
            duration = _measure_wav_duration_seconds(temp_wav_path)
            if not math.isfinite(duration) or duration <= 0:
                raise RuntimeError("Gnani TTS returned invalid audio duration")
            return duration
        except ValueError:
            raise
        except requests.exceptions.RequestException as exc:
            sanitized = _sanitize_error_text(str(exc), api_key)
            if attempt < max_attempts - 1:
                delay = _GNANI_BACKOFF_SCHEDULE_SECONDS[attempt]
                logger.warning(
                    f"Gnani TTS network error ({type(exc).__name__}: {sanitized}); "
                    f"retrying in {delay:.1f}s"
                )
                sleep_fn(delay)
                continue
            raise RuntimeError(f"Gnani TTS request failed: {sanitized}") from None
        finally:
            if response is not None:
                response.close()

    raise RuntimeError("Gnani TTS exhausted retries")


def _append_chunk_subtitles(
    sub_maker: SubMaker,
    chunk_text: str,
    chunk_start_seconds: float,
    chunk_duration_seconds: float,
) -> None:
    """Populate `SubMaker` cues aligned strictly to this chunk's measured duration."""
    temp = tts_audio.ensure_legacy_submaker_fields(SubMaker())
    tts_audio.populate_legacy_submaker_with_full_text(
        sub_maker=temp,
        text=chunk_text,
        audio_duration_seconds=chunk_duration_seconds,
    )
    offset_100ns = int(round(chunk_start_seconds * 10_000_000))
    for sub_text, (rel_start, rel_end) in zip(temp.subs, temp.offset):
        sub_maker.subs.append(sub_text)
        sub_maker.offset.append((offset_100ns + rel_start, offset_100ns + rel_end))


def gnani_tts(
    text: str,
    voice_name: str,
    voice_rate: float,
    voice_file: str,
    voice_volume: float = 1.0,
    *,
    model: str = "",
    language: str = "",
    api_key: str = "",
    sleep_fn=time.sleep,
) -> Union[SubMaker, None]:
    """Synthesize text sequentially via Gnani REST TTS and return chunk-aligned SubMaker."""
    from pydub import AudioSegment

    cleaned_text = (text or "").strip()
    if not cleaned_text:
        logger.error("Gnani TTS text is empty")
        return None

    effective_key = (api_key or "").strip() or get_gnani_api_key()
    if not effective_key:
        logger.error("Gnani API key is not set (set gnani.api_key, app.gnani_api_key, or GNANI_API_KEY)")
        return None

    resolved_model = model if model in GNANI_TTS_MODELS else get_gnani_model()
    actual_voice = parse_gnani_voice_name(voice_name) or get_gnani_default_voice()

    # Keep voice compatible with its model catalog to avoid 400 mismatch when callers omit model.
    if actual_voice in GNANI_TIMBRE_V2_5_VOICES and actual_voice not in GNANI_TIMBRE_V3_VOICES:
        if not model:
            resolved_model = "timbre-v2.5"
    elif actual_voice in GNANI_TIMBRE_V3_VOICES and actual_voice not in GNANI_TIMBRE_V2_5_VOICES:
        if not model:
            resolved_model = "timbre-v3.0"

    configured_lang = language or get_gnani_language()
    effective_lang = resolve_gnani_language(cleaned_text, configured_lang)
    effective_speed = normalize_gnani_speed(voice_rate, resolved_model)

    chunks = split_text_for_gnani(cleaned_text)
    if not chunks:
        logger.error("Gnani TTS produced no non-empty text chunks")
        return None

    tts_audio.configure_pydub_ffmpeg(AudioSegment)
    tts_audio.ensure_file_path_exists(voice_file)

    output_dir = os.path.dirname(os.path.abspath(voice_file)) or "."
    output_ext = utils.parse_extension(voice_file) or "wav"

    sub_maker = tts_audio.ensure_legacy_submaker_fields(SubMaker())
    logger.info(
        f"start gnani tts: model={resolved_model}, voice={actual_voice}, "
        f"language={effective_lang}, speed={effective_speed}, chunks={len(chunks)}"
    )

    try:
        with tempfile.TemporaryDirectory(prefix=".gnani-tts-", dir=output_dir) as work_dir:
            combined_segment: AudioSegment | None = None
            elapsed_seconds = 0.0

            for index, chunk_text in enumerate(chunks):
                if index > 0:
                    # Respect Gnani's 1 req/sec concurrency/rate limit across chunks.
                    sleep_fn(_GNANI_INTER_CHUNK_DELAY_SECONDS)

                chunk_wav = os.path.join(work_dir, f"chunk-{index:04d}.wav")
                chunk_duration = _synthesize_single_chunk(
                    chunk_text=chunk_text,
                    voice_id=actual_voice,
                    model=resolved_model,
                    language=effective_lang,
                    speed=effective_speed,
                    api_key=effective_key,
                    temp_wav_path=chunk_wav,
                    sleep_fn=sleep_fn,
                )
                _append_chunk_subtitles(
                    sub_maker,
                    chunk_text=chunk_text,
                    chunk_start_seconds=elapsed_seconds,
                    chunk_duration_seconds=chunk_duration,
                )
                elapsed_seconds += chunk_duration

                segment = AudioSegment.from_wav(chunk_wav)
                combined_segment = segment if combined_segment is None else (combined_segment + segment)

            if combined_segment is None or len(combined_segment) <= 0:
                raise RuntimeError("Gnani TTS generated empty audio")

            staged_out = os.path.join(work_dir, f"output.{output_ext}")
            exported = combined_segment.export(staged_out, format=output_ext)
            if exported is not None:
                exported.close()

            os.replace(staged_out, voice_file)

        sub_maker.duration = elapsed_seconds
        logger.success(
            f"gnani tts succeeded: {voice_file} ({elapsed_seconds:.2f}s across {len(chunks)} chunk(s))"
        )
        return sub_maker
    except Exception as exc:
        logger.error(f"gnani tts failed: {_sanitize_error_text(str(exc), effective_key)}")
        return None


def synthesize(text, voice_name, voice_rate, voice_file, voice_volume):
    parsed = parse_gnani_voice_name(voice_name)
    if not parsed:
        logger.error(f"Invalid gnani voice name format: {voice_name}")
        return None
    model = ""
    if str(voice_name or "").startswith("gnani:"):
        tail = str(voice_name).split(":", 1)[1].strip()
        if ":" in tail:
            maybe_model = tail.split(":", 1)[0].strip()
            if maybe_model in GNANI_TTS_MODELS:
                model = maybe_model
    return gnani_tts(
        text,
        parsed,
        voice_rate,
        voice_file,
        voice_volume,
        model=model,
    )
