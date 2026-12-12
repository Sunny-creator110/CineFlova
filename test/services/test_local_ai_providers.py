"""Tests for Ollama JSON terms hardening, NVIDIA NIM LLM/video, and local AI sidecar."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests
from openai.types.chat import ChatCompletion

from app.models.llm_provider import LLM_PROVIDER_CATEGORIES, get_llm_provider
from app.models.schema import MaterialInfo, VideoAspect, VideoParams
from app.providers.llm.adapters import openai as openai_adapter
from app.providers.material.registry import MATERIAL_PROVIDERS, VIDEO_SOURCE_GROUPS
from app.services import llm, local_ai_video, material, nvidia_nim_video, task


def test_registry_registers_nvidia_nim_and_local_ai_video():
    nim_llm = get_llm_provider("nvidia_nim")
    assert nim_llm is not None
    assert nim_llm.adapter == "openai_compatible"
    assert nim_llm.default_base_url == "https://integrate.api.nvidia.com/v1"
    assert LLM_PROVIDER_CATEGORIES["nvidia_nim"] == "official"

    for pid in ("nvidia_nim_video", "local_ai_video"):
        assert pid in MATERIAL_PROVIDERS
        assert MATERIAL_PROVIDERS[pid].group == "ai_video"
        assert pid in VIDEO_SOURCE_GROUPS["ai_video"]


def _mock_chat_completion(content: str, finish_reason: str = "stop") -> MagicMock:
    msg = SimpleNamespace(content=content)
    completion = MagicMock(spec=ChatCompletion)
    completion.choices = [SimpleNamespace(finish_reason=finish_reason, message=msg)]
    return completion


def test_generate_terms_ollama_uses_json_mode_and_falls_back_silently():
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        if kwargs.get("response_format") == {"type": "json_object"}:
            raise RuntimeError("json_object unsupported by mock server")
        return _mock_chat_completion('Here are terms:\n["sunrise beach", "ocean waves"]')

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = fake_create
    mock_client.close = MagicMock()

    with patch.object(openai_adapter, "OpenAI", return_value=mock_client):
        terms = llm.generate_terms(
            video_subject="ocean",
            video_script="Waves crash along a bright coastline.",
            amount=2,
            app_config={
                "llm_provider": "ollama",
                "ollama_model_name": "qwen3:8b",
                "ollama_base_url": "http://127.0.0.1:11434/v1",
            },
        )

    assert terms == ["sunrise beach", "ocean waves"]
    assert len(calls) == 2
    assert calls[0]["response_format"] == {"type": "json_object"}
    assert calls[0]["messages"][0] == {
        "role": "system",
        "content": "Return only a JSON array of strings.",
    }
    assert "response_format" not in calls[1]
    assert len(calls[1]["messages"]) == 1


def test_generate_terms_ollama_accepts_wrapped_json_object_array():
    completion = _mock_chat_completion('{"terms": ["mountain sunrise", "pine forest"]}')
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = completion
    mock_client.close = MagicMock()

    with patch.object(openai_adapter, "OpenAI", return_value=mock_client):
        terms = llm.generate_terms(
            video_subject="mountains",
            video_script="Morning light hits the ridge.",
            amount=2,
            app_config={
                "llm_provider": "ollama",
                "ollama_model_name": "gemma3:9b",
                "ollama_base_url": "http://127.0.0.1:11434/v1",
            },
        )

    assert terms == ["mountain sunrise", "pine forest"]
    mock_client.chat.completions.create.assert_called_once()


def _mock_http_response(status_code=200, payload=None, headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = payload if payload is not None else {}
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_local_ai_video_poll_loop_done_failed_timeout(tmp_path):
    settings = local_ai_video.VideoSettings(
        base_url="http://127.0.0.1:8188",
        model="ltx-video",
        poll_interval=0.01,
        run_timeout=1.0,
    )
    fake_mp4 = tmp_path / "local_ai_video-job1.mp4"
    fake_mp4.write_bytes(b"mp4")

    # 1) Done path: POST /generate -> queued -> running -> done -> download
    responses = [
        _mock_http_response(200, {"job_id": "job-1"}),
        _mock_http_response(200, {"status": "queued", "progress": 0.0}),
        _mock_http_response(200, {"status": "running", "progress": 0.5}),
        _mock_http_response(200, {"status": "done", "progress": 1.0, "video_url": "/videos/job-1.mp4"}),
    ]
    with (
        patch.object(local_ai_video, "_request", side_effect=responses),
        patch.object(local_ai_video, "download_content", return_value=(fake_mp4, 4.5, 480, 832)),
        patch.object(local_ai_video.time, "sleep"),
    ):
        info = local_ai_video.generate_video(
            search_term="ocean waves",
            video_aspect=VideoAspect.portrait,
            output_dir=str(tmp_path),
            settings=settings,
            duration_seconds=5,
        )
    assert info.provider == "local_ai_video"
    assert info.url == str(fake_mp4)
    assert info.duration == 4.5
    assert info.source_info["asset_id"] == "job-1"
    assert "Cinematic shot of ocean waves" in info.source_info["search_term"]

    # 2) Failed status raises LocalAIVideoError with server message
    failed_responses = [
        _mock_http_response(200, {"job_id": "job-2"}),
        _mock_http_response(200, {"status": "failed", "error": "CUDA out of memory"}),
    ]
    with (
        patch.object(local_ai_video, "_request", side_effect=failed_responses),
        pytest.raises(local_ai_video.LocalAIVideoError, match="CUDA out of memory") as exc_info,
    ):
        local_ai_video.generate_video(
            search_term="forest",
            video_aspect=VideoAspect.portrait,
            output_dir=str(tmp_path),
            settings=settings,
        )
    assert exc_info.value.task_id == "job-2"

    # 3) Timeout path
    timeout_settings = local_ai_video.VideoSettings(
        base_url="http://127.0.0.1:8188",
        model="ltx-video",
        poll_interval=0.01,
        run_timeout=0.05,
    )
    monotonic_ticks = iter([0.0, 0.01, 0.02, 0.1])
    with (
        patch.object(local_ai_video, "_request", side_effect=[
            _mock_http_response(200, {"job_id": "job-3"}),
            _mock_http_response(200, {"status": "running", "progress": 0.2}),
        ]),
        patch.object(local_ai_video.time, "monotonic", side_effect=monotonic_ticks),
        patch.object(local_ai_video.time, "sleep"),
        pytest.raises(local_ai_video.LocalAIVideoError, match="timeout") as timeout_exc,
    ):
        local_ai_video.generate_video(
            search_term="desert",
            video_aspect=VideoAspect.portrait,
            output_dir=str(tmp_path),
            settings=timeout_settings,
        )
    assert timeout_exc.value.task_id == "job-3"


def test_task_preflight_fails_fast_when_local_ai_sidecar_unreachable():
    params = VideoParams(
        video_subject="space exploration",
        video_source="local_ai_video",
        video_aspect=VideoAspect.portrait,
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(task.utils, "check_ffmpeg_ready", return_value=True))
        stack.enter_context(patch.object(task.sm.state, "update_task"))
        mark_failed = stack.enter_context(patch.object(task, "_mark_task_failed", return_value=None))
        gen_script = stack.enter_context(patch.object(task, "generate_script"))
        stack.enter_context(
            patch.object(
                task.local_ai_video,
                "_request",
                side_effect=requests.ConnectionError("connection refused"),
            )
        )
        task._run_pipeline("preflight-local-down", params, stop_at="video")

    mark_failed.assert_called_once()
    assert mark_failed.call_args.args[1] == "preflight"
    assert "unreachable" in mark_failed.call_args.args[2]
    gen_script.assert_not_called()


def test_nvidia_nim_video_async_flow_and_redaction(tmp_path):
    settings = nvidia_nim_video.VideoSettings(
        key="nvapi-secret-token",
        base_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/cosmos-predict2-2b-text2world",
        poll_interval=0.01,
        run_timeout=5.0,
    )
    fake_mp4 = tmp_path / "nvidia_nim_video-nim1.mp4"
    fake_mp4.write_bytes(b"mp4")

    responses = [
        _mock_http_response(202, {"id": "nim-task-1", "status": "queued"}),
        _mock_http_response(200, {"id": "nim-task-1", "status": "completed", "video_url": "https://cdn.example/out.mp4"}),
    ]
    with (
        patch.object(nvidia_nim_video, "_request", side_effect=responses),
        patch.object(nvidia_nim_video, "download_content", return_value=(fake_mp4, 5.0, 1280, 720)),
        patch.object(nvidia_nim_video.time, "sleep"),
    ):
        info = nvidia_nim_video.generate_video(
            search_term="mountain lake",
            video_aspect=VideoAspect.landscape,
            output_dir=str(tmp_path),
            settings=settings,
        )
    assert info.provider == "nvidia_nim_video"
    assert info.source_info["asset_id"] == "nim-task-1"
    assert "nvapi-secret-token" not in str(info.source_info)

    # Error redaction check
    err_resp = _mock_http_response(
        401,
        {"error": {"message": "Invalid key nvapi-secret-token rejected"}},
    )
    with (
        patch.object(nvidia_nim_video, "_request", return_value=err_resp),
        pytest.raises(nvidia_nim_video.NvidiaNimVideoError) as err_info,
    ):
        nvidia_nim_video.generate_video(
            search_term="mountain lake",
            video_aspect=VideoAspect.landscape,
            output_dir=str(tmp_path),
            settings=settings,
        )
    assert "nvapi-secret-token" not in str(err_info.value)


def test_prepare_prompt_and_per_clip_progress(tmp_path):
    # Template expansion and enrich fallback
    assert (
        local_ai_video.prepare_prompt("ltx-video", "sunset cliffs")
        == "Cinematic shot of sunset cliffs, dynamic camera movement, high detail, natural lighting"
    )
    with patch("app.services.llm._generate_response", side_effect=RuntimeError("llm down")):
        assert (
            nvidia_nim_video.prepare_prompt("model", "sunset cliffs", enrich=True)
            == "Cinematic shot of sunset cliffs, dynamic camera movement, high detail, natural lighting"
        )

    # Per-clip progress callback advances proportionally in _download_paid_content_on_demand
    progress_updates = []
    item = MaterialInfo(provider="local_ai_video", url=str(tmp_path / "c.mp4"), duration=5.0)
    with (
        patch.object(material, "_persist_material_sources"),
        patch.object(material.utils, "task_dir", return_value=str(tmp_path)),
    ):
        paths = material._download_paid_content_on_demand(
            task_id="prog-1",
            search_terms=["shot 1", "shot 2", "shot 3"],
            video_aspect=VideoAspect.portrait,
            audio_duration=10.0,
            max_clip_duration=5,
            generate_video=lambda **kwargs: item,
            error_type=local_ai_video.LocalAIVideoError,
            label="Local AI",
            progress_callback=progress_updates.append,
        )
    assert len(paths) == 2
    assert progress_updates == [0.5, 1.0]
