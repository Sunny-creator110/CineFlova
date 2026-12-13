"""Unit tests for Gnani TTS, Bengali/Hindi subtitle fonts, and Material Source consistency."""

import io
import json
from pathlib import Path
from unittest.mock import patch
import wave

import pytest
from streamlit.testing.v1 import AppTest

from app.config import config
from app.providers.tts import azure, gnani
from app.providers.tts.voices import describe_voices
from app.services import voice
from webui.features.subtitle.font_catalog import discover_fonts
from webui.features.subtitle.panel import preferred_font_for_language


def _make_wav_bytes(duration_seconds: float = 0.6, sample_rate: int = 48000) -> bytes:
    buf = io.BytesIO()
    frames = max(int(round(duration_seconds * sample_rate)), 1)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self._body = body

    def iter_content(self, chunk_size: int = 4096):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]

    def close(self):
        return None


def test_gnani_speed_normalization_matches_model_limits():
    # timbre-v3.0 only accepts 0.8, 1.0, 1.2
    assert gnani.normalize_gnani_speed(0.8, "timbre-v3.0") == 0.8
    assert gnani.normalize_gnani_speed(0.85, "timbre-v3.0") == 0.8
    assert gnani.normalize_gnani_speed(0.9, "timbre-v3.0") == 1.0
    assert gnani.normalize_gnani_speed(1.15, "timbre-v3.0") == 1.2
    assert gnani.normalize_gnani_speed(2.0, "timbre-v3.0") == 1.2
    # timbre-v2.5 clamps between 0.85 and 1.15
    assert gnani.normalize_gnani_speed(0.5, "timbre-v2.5") == 0.85
    assert gnani.normalize_gnani_speed(1.0, "timbre-v2.5") == 1.0
    assert gnani.normalize_gnani_speed(1.6, "timbre-v2.5") == 1.15


def test_gnani_splits_long_bengali_and_hindi_scripts_under_limit():
    sentence_bn = "নমস্কার, আজ আমরা একটি নতুন বিষয় নিয়ে আলোচনা করব।"
    long_text = " ".join([sentence_bn] * 80)
    assert len(long_text) > gnani.GNANI_MAX_CHARS_PER_REQUEST

    chunks = gnani.split_text_for_gnani(long_text)
    assert len(chunks) >= 2
    assert all(len(chunk) <= gnani.GNANI_MAX_CHARS_PER_REQUEST for chunk in chunks)
    assert "".join(chunks).count("নমস্কার") == 80


def test_gnani_supported_languages_exclude_odia():
    assert "bn-IN" in gnani.GNANI_SUPPORTED_LANGUAGES
    assert "hi-IN" in gnani.GNANI_SUPPORTED_LANGUAGES
    assert "od-IN" not in gnani.GNANI_SUPPORTED_LANGUAGES
    assert "or-IN" not in gnani.GNANI_SUPPORTED_LANGUAGES


def test_gnani_catalogs_are_model_isolated():
    v3_voices = gnani.get_gnani_voices("timbre-v3.0")
    v25_voices = gnani.get_gnani_voices("timbre-v2.5")
    assert "gnani:Shivani" in v3_voices
    assert "gnani:Nalini" not in v3_voices
    assert "gnani:Nalini" in v25_voices
    assert "gnani:Kirra" in v25_voices
    assert "gnani:Shivani" not in v25_voices

    v25_meta = {opt.value: opt for opt in describe_voices("gnani", v25_voices)}
    assert v25_meta["gnani:Kirra"].locale == "bn-IN"
    assert v25_meta["gnani:Dhruva"].gender == "Male"


def test_gnani_sequential_synthesis_retries_429_and_tracks_real_chunk_timings(tmp_path):
    wav_one = _make_wav_bytes(0.5)
    wav_two = _make_wav_bytes(0.8)
    rate_limit_body = json.dumps(
        {
            "detail": {
                "error_code": "RATE_LIMITED",
                "message": "Only 1 active request is allowed at a time.",
                "status_code": 429,
            }
        }
    ).encode("utf-8")

    responses = [
        _FakeResponse(429, rate_limit_body),
        _FakeResponse(200, wav_one),
        _FakeResponse(200, wav_two),
    ]
    recorded_payloads = []
    sleeps = []

    def fake_post(url, json=None, headers=None, **kwargs):
        assert url == gnani.GNANI_TTS_ENDPOINT
        assert headers["X-API-Key-ID"] == "gnani-secret-key"
        recorded_payloads.append(json)
        return responses.pop(0)

    out_wav = tmp_path / "gnani_out.wav"
    long_bn = ("প্রথম বাক্য এখানে শেষ। " * 70).strip() + " " + ("দ্বিতীয় অংশ এখানে। " * 70).strip()
    assert len(gnani.split_text_for_gnani(long_bn)) == 2

    with (
        patch("app.providers.tts.gnani.requests.post", side_effect=fake_post),
        patch("app.providers.tts.gnani.tts_audio.validate_remote_tts_audio"),
    ):
        sub_maker = gnani.gnani_tts(
            text=long_bn,
            voice_name="gnani:Shivani",
            voice_rate=1.15,
            voice_file=str(out_wav),
            model="timbre-v3.0",
            language="bn-IN",
            api_key="gnani-secret-key",
            sleep_fn=sleeps.append,
        )

    assert sub_maker is not None
    assert out_wav.is_file()
    assert len(recorded_payloads) == 3  # 1 retry + 2 chunks
    assert all(p["speed"] == 1.2 for p in recorded_payloads)
    assert all(p["language"] == "bn-IN" for p in recorded_payloads)
    assert sleeps == [1.5, 1.05]  # backoff on 429 + sequential inter-chunk pacing
    assert abs(sub_maker.duration - 1.3) < 0.05
    assert sub_maker.offset[-1][1] == pytest.approx(int(round(1.3 * 10_000_000)), abs=50_000)


def test_gnani_fails_fast_on_400_and_redacts_secret(tmp_path):
    bad_req = json.dumps({"success": False, "message": "Voice not found", "status_code": 400}).encode("utf-8")
    out_wav = tmp_path / "fail.wav"
    with patch("app.providers.tts.gnani.requests.post", return_value=_FakeResponse(400, bad_req)) as mock_post:
        result = gnani.gnani_tts(
            text="নমস্কার",
            voice_name="gnani:WrongVoice",
            voice_rate=1.0,
            voice_file=str(out_wav),
            model="timbre-v3.0",
            language="bn-IN",
            api_key="super-secret-token",
            sleep_fn=lambda _: None,
        )
    assert result is None
    assert mock_post.call_count == 1
    assert gnani._sanitize_error_text("err super-secret-token here", "super-secret-token") == "err [REDACTED] here"


def test_gnani_subtitle_file_generation_uses_chunk_cues(tmp_path):
    wav_bytes = _make_wav_bytes(1.0)
    out_wav = tmp_path / "voice.wav"
    srt_file = tmp_path / "subtitle.srt"
    script = "প্রথম বাক্য। দ্বিতীয় বাক্য।"

    with (
        patch("app.providers.tts.gnani.requests.post", return_value=_FakeResponse(200, wav_bytes)),
        patch("app.providers.tts.gnani.tts_audio.validate_remote_tts_audio"),
    ):
        sub_maker = gnani.gnani_tts(
            text=script,
            voice_name="gnani:Shivani",
            voice_rate=1.0,
            voice_file=str(out_wav),
            model="timbre-v3.0",
            language="bn-IN",
            api_key="k",
            sleep_fn=lambda _: None,
        )
    assert sub_maker is not None
    voice.create_subtitle(sub_maker=sub_maker, text=script, subtitle_file=str(srt_file))
    srt_content = srt_file.read_text(encoding="utf-8")
    assert "প্রথম বাক্য" in srt_content
    assert "দ্বিতীয় বাক্য" in srt_content


def test_indic_fonts_present_and_auto_selected():
    from app.utils import utils

    fonts = discover_fonts(utils.font_dir())
    assert "NotoSansBengali-Regular.ttf" in fonts
    assert "NotoSansDevanagari-Regular.ttf" in fonts
    assert preferred_font_for_language("bn-IN", fonts) == "NotoSansBengali-Regular.ttf"
    assert preferred_font_for_language("hi-IN", fonts) == "NotoSansDevanagari-Regular.ttf"
    assert preferred_font_for_language("en-US", fonts) is None


def test_webui_gnani_settings_indic_font_and_material_source_sync():
    main_py = str(Path(__file__).resolve().parents[2] / "webui" / "Main.py")
    test_app = dict(config.app, video_source="coverr", coverr_api_keys=["coverr-test"], pexels_api_keys=[])
    test_ui = dict(
        config.ui,
        language="en",
        video_language="en-US",
        voice_mode="tts",
        tts_server="azure-tts-v1",
        font_name="MicrosoftYaHeiBold.ttc",
    )
    test_gnani = dict(config.gnani, api_key="", model="timbre-v3.0", language="auto", voice="Shivani")

    with (
        patch.object(config, "app", test_app),
        patch.object(config, "ui", test_ui),
        patch.object(config, "gnani", test_gnani),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(config, "save_config"),
        patch.object(azure, "get_all_azure_voices", return_value=["en-US-JennyNeural-Female"]),
    ):
        app = AppTest.from_file(main_py, default_timeout=60)
        app.session_state["ui_language"] = "en"
        app.run()
        assert not app.exception
        # Material source reflects active/configured Coverr and keeps English default font unchanged.
        assert app.session_state["video_source_select_en"] == "coverr"
        assert app.session_state["font_name_select_en"] == "MicrosoftYaHeiBold.ttc"

        # Switching script language to bn-IN auto-selects NotoSansBengali and syncs Gnani language.
        next(w for w in app.selectbox if str(w.key).startswith("script_language_select_")).set_value("bn-IN").run()
        assert not app.exception
        assert app.session_state["font_name_select_en"] == "NotoSansBengali-Regular.ttf"
        assert test_gnani["language"] == "bn-IN"

        # Opening Settings -> Voiceover Service -> Gnani renders key, model, language, and voice inputs.
        app.session_state["settings_dialog_open"] = True
        app.session_state["settings_dialog_target_tab"] = "tts"
        app.run()
        next(w for w in app.button if w.key == "provider_manager_tts_item_gnani").click().run()
        assert not app.exception
        assert next(w for w in app.text_input if w.key == "gnani_api_key_input")
        assert next(w for w in app.selectbox if str(w.key).startswith("gnani_model_select"))
        assert next(w for w in app.selectbox if str(w.key).startswith("gnani_language_select"))
        assert next(w for w in app.selectbox if str(w.key).startswith("gnani_voice_select"))
