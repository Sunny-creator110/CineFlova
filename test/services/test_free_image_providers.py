"""Unit tests for Cloudflare Workers AI and Pollinations free AI image providers."""

import base64
import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import pytest
import requests

from app.config import config
from app.models.schema import ImageStyle, MaterialInfo, VideoAspect, VideoParams
from app.providers.material import free_image
from app.services import llm, material, state as sm, version_checker


def _png_bytes(width: int = 512, height: int = 512, color: str = "orange") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, status_code: int, *, json_data=None, content: bytes = b"", headers=None, text: str = ""):
        self.status_code = status_code
        self._json = json_data
        self.content = content
        self.headers = headers or {}
        self.text = text

    def json(self):
        if self._json is None:
            raise ValueError("not json")
        return self._json

    def close(self):
        return None


def test_script_segmentation_caps_scenes_and_splits_indic_punctuation():
    long_bn = " ".join([f"বাক্য নম্বর {i} এখানে।" for i in range(1, 25)])
    segments = free_image.segment_script_for_images(long_bn, max_scenes=10)
    assert 1 <= len(segments) <= 10
    assert "বাক্য নম্বর 1 এখানে" in segments[0]
    assert "বাক্য নম্বর 24 এখানে" in segments[-1]


def test_consistent_image_prompt_keeps_style_and_aspect_framing():
    p1 = free_image.build_consistent_image_prompt(
        "Bengali village, Durga Puja pandal, dhak drummers",
        VideoAspect.portrait,
    )
    p2 = free_image.build_consistent_image_prompt(
        "Terracotta temple courtyard at golden hour",
        VideoAspect.portrait,
    )
    assert "vertical 9:16 portrait framing" in p1
    assert "vertical 9:16 portrait framing" in p2
    assert free_image.DEFAULT_IMAGE_STYLE_SUFFIX in p1
    assert free_image.DEFAULT_IMAGE_STYLE_SUFFIX in p2
    assert "Bengali village, Durga Puja pandal, dhak drummers" in p1


def test_llm_generate_image_prompts_preserves_cultural_context_and_caps():
    bn_script = "বাংলার গ্রামে দুর্গাপূজার সকাল। মণ্ডপে ঢাকের আওয়াজ ভাসে।"
    expected = [
        "Bengali village morning courtyard during Durga Puja, festive bamboo pandal entrance, warm golden sunlight",
        "Traditional dhak drummers in white panjabi playing inside decorated Durga Puja pandal, marigold garlands",
    ]
    with patch.object(llm, "_generate_response", return_value=json.dumps(expected)):
        prompts = llm.generate_image_prompts("দুর্গাপূজা", bn_script, max_scenes=10)
    assert prompts == expected


def test_cloudflare_image_decodes_base64_crops_portrait_caches_and_retries_429(tmp_path):
    raw_b64 = base64.b64encode(_png_bytes(1024, 1024)).decode("ascii")
    rate_limit = _FakeResponse(
        429,
        json_data={"success": False, "errors": [{"code": 1000, "message": "Free neuron quota exceeded"}]},
    )
    success = _FakeResponse(
        200,
        json_data={"success": True, "errors": [], "result": {"image": raw_b64}},
        headers={"Content-Type": "application/json"},
    )
    captured_calls = []
    sleeps = []

    def fake_post(url, json=None, headers=None, **kwargs):
        captured_calls.append((url, json, headers))
        return rate_limit if len(captured_calls) == 1 else success

    with (
        patch.dict(
            config.app,
            {
                "cloudflare_account_id": "cf-acc-123",
                "cloudflare_api_token": "cf-secret-tok",
                "cloudflare_image_model": "@cf/black-forest-labs/flux-1-schnell",
            },
        ),
        patch("app.providers.material.free_image.utils.storage_dir", return_value=str(tmp_path / "cache")),
        patch("app.providers.material.free_image.requests.post", side_effect=fake_post),
    ):
        items = free_image.generate_images_cloudflare(
            search_term="Bengali village, Durga Puja pandal",
            minimum_duration=4,
            video_aspect=VideoAspect.portrait,
            save_dir=str(tmp_path / "out1"),
            sleep_fn=sleeps.append,
        )
        # Second call with exact same prompt & aspect should hit prompt cache cleanly.
        cached_items = free_image.generate_images_cloudflare(
            search_term="Bengali village, Durga Puja pandal",
            minimum_duration=4,
            video_aspect=VideoAspect.portrait,
            save_dir=str(tmp_path / "out2"),
            sleep_fn=sleeps.append,
        )

    assert len(captured_calls) == 2  # 1 retry + 1 success; 0 calls on cache hit
    assert sleeps == [2.0]
    url, payload, headers = captured_calls[1]
    assert url == "https://api.cloudflare.com/client/v4/accounts/cf-acc-123/ai/run/@cf/black-forest-labs/flux-1-schnell"
    assert headers["Authorization"] == "Bearer cf-secret-tok"
    assert payload["steps"] == 4
    assert len(items) == 1
    assert items[0].provider == "cloudflare_image"
    with Image.open(items[0].url) as rendered:
        assert rendered.size == (576, 1024)  # 9:16 portrait cropped cleanly from 1024x1024
    assert len(cached_items) == 1
    assert cached_items[0].source_info["rendition"]["id"] == "cache"
    assert Path(cached_items[0].url).is_file()


def test_cloudflare_bad_token_raises_readable_redacted_error(tmp_path):
    unauthorized = _FakeResponse(
        401,
        json_data={"success": False, "errors": [{"code": 9109, "message": "Invalid access token secret-tok-99"}]},
    )
    with (
        patch.dict(
            config.app,
            {"cloudflare_account_id": "acc-secret", "cloudflare_api_token": "secret-tok-99"},
        ),
        patch("app.providers.material.free_image.utils.storage_dir", return_value=str(tmp_path / "cache")),
        patch("app.providers.material.free_image.requests.post", return_value=unauthorized),
    ):
        with pytest.raises(free_image.FreeImageError) as exc_info:
            free_image.generate_images_cloudflare(
                "sunrise", 3, VideoAspect.portrait, save_dir=str(tmp_path), sleep_fn=lambda _: None
            )
    msg = str(exc_info.value)
    assert "invalid Account ID or API Token" in msg
    assert "secret-tok-99" not in msg


def test_pollinations_image_builds_url_matches_aspect_and_handles_timeouts(tmp_path):
    jpeg_bytes = _png_bytes(576, 1024, color="teal")
    seen_urls = []
    sleeps = []

    def fake_get(url, **kwargs):
        seen_urls.append(url)
        if len(seen_urls) == 1:
            raise requests.exceptions.ReadTimeout("timed out")
        return _FakeResponse(200, content=jpeg_bytes, headers={"Content-Type": "image/jpeg"})

    with (
        patch("app.providers.material.free_image.utils.storage_dir", return_value=str(tmp_path / "cache")),
        patch("app.providers.material.free_image.requests.get", side_effect=fake_get),
    ):
        items = free_image.generate_images_pollinations(
            "Kolkata tram tracks in monsoon rain",
            minimum_duration=3,
            video_aspect=VideoAspect.portrait,
            save_dir=str(tmp_path / "out"),
            sleep_fn=sleeps.append,
        )

    assert len(seen_urls) == 2
    assert sleeps == [2.0]
    assert seen_urls[0].startswith("https://image.pollinations.ai/prompt/")
    assert "width=576&height=1024&model=flux&nologo=true" in seen_urls[0]
    assert items[0].provider == "pollinations_image"
    assert items[0].source_info["rendition"]["width"] == 576
    assert items[0].source_info["rendition"]["height"] == 1024


def test_material_download_caps_free_ai_images_and_preserves_coverr(tmp_path):
    terms = [f"scene {i}" for i in range(18)]
    generated_calls = []

    def fake_cf(search_term, minimum_duration, video_aspect, save_dir, image_style=ImageStyle.realistic):
        generated_calls.append((search_term, image_style))
        p = tmp_path / f"{len(generated_calls)}.png"
        p.write_bytes(_png_bytes(576, 1024))
        return [MaterialInfo(provider="cloudflare_image", url=str(p), duration=minimum_duration)]

    with (
        patch.object(material, "_persist_material_sources"),
        patch.object(material.free_image, "generate_images_cloudflare", side_effect=fake_cf),
        patch.object(material, "_render_openai_image_video", return_value=str(tmp_path / "clip.mp4")),
        patch.dict(material.config.app, {"material_directory": str(tmp_path)}),
    ):
        clips = material.download_videos(
            "cap-test",
            terms,
            source="cloudflare_image",
            video_aspect=VideoAspect.portrait,
            audio_duration=60.0,
            max_clip_duration=3,
            image_style=ImageStyle.cartoon,
        )

    assert len(generated_calls) == free_image.MAX_FREE_IMAGES_PER_VIDEO == 10
    assert all(style == ImageStyle.cartoon for _, style in generated_calls)
    assert len(clips) == 10


def test_image_style_presets_append_consistent_fixed_english_phrases():
    default_params = VideoParams(video_subject="durga puja")
    assert default_params.image_style == ImageStyle.realistic

    for style in (ImageStyle.realistic, ImageStyle.cartoon, ImageStyle.storybook_painting):
        p1 = free_image.build_consistent_image_prompt(
            "Bengali village courtyard at sunrise",
            VideoAspect.portrait,
            image_style=style,
        )
        p2 = free_image.build_consistent_image_prompt(
            "Festival pandal lanterns at dusk",
            VideoAspect.portrait,
            image_style=style,
        )
        expected_phrase = free_image.IMAGE_STYLE_PRESETS[style.value]
        assert expected_phrase in p1
        assert expected_phrase in p2

    assert free_image.IMAGE_STYLE_PRESETS["cartoon"] != free_image.IMAGE_STYLE_PRESETS["realistic"]
    assert free_image.IMAGE_STYLE_PRESETS["storybook_painting"] != free_image.IMAGE_STYLE_PRESETS["cartoon"]


def test_webui_image_style_dropdown_persists_and_restores(tmp_path):
    from streamlit.testing.v1 import AppTest

    webui_main = Path(__file__).resolve().parents[2] / "webui" / "Main.py"

    def _select(app, key):
        return next(v for v in app.selectbox if v.key == key or str(v.key).startswith(key + "_"))

    with (
        patch.object(
            config,
            "app",
            {
                "video_source": "pollinations_image",
                "llm_provider": "gemini",
                "video_language": "en-US",
            },
        ),
        patch.object(config, "ui", {"language": "en", "voice_mode": "none"}),
        patch.object(config, "try_save_config", return_value=True),
        patch.object(sm.state, "get_all_tasks", return_value=([], 0)),
        patch.object(
            version_checker,
            "poll_available_update",
            return_value=version_checker.UpdateCheckSnapshot(complete=True),
        ),
        patch("app.utils.utils.task_dir", return_value=str(tmp_path)),
    ):
        app = AppTest.from_file(str(webui_main), default_timeout=60)
        app.session_state["ui_language"] = "en"
        app.run()
        assert not app.exception

        style_widget = _select(app, "image_style_select")
        assert style_widget.label == "Image Style"
        assert style_widget.value == "realistic"
        assert style_widget.options == ["Realistic", "Cartoon", "Storybook Painting"]

        style_widget.select("cartoon").run()
        assert not app.exception
        assert config.ui["image_style"] == "cartoon"

        # Hidden for non-free-AI-image stock sources.
        app.session_state["video_source_select_en"] = "pexels"
        app.run()
        assert not app.exception
        assert not any(str(v.key).startswith("image_style_select") for v in app.selectbox)

        # Restores onto Cloudflare Workers AI too, including Storybook Painting.
        restored = VideoParams(
            video_subject="story",
            video_source="cloudflare_image",
            image_style="storybook_painting",
        ).model_dump(mode="json")
        app.session_state["task_restore_payload"] = {"params": restored, "task_id": "style-test"}
        app.run()
        assert not app.exception
        assert _select(app, "image_style_select").value == "storybook_painting"
