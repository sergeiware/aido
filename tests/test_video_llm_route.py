"""Tests for LLMRoute node (T-06)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from aido.video.models import SceneSegment
from aido.video.nodes.llm_route import (
    _is_resource_exhausted,
    _merge_llm_into_scenes,
    run_llm_route,
)


def _make_scene(scene_id: int, ocr_text: list[str] | None = None) -> SceneSegment:
    return SceneSegment(
        scene_id=scene_id,
        start_time="00:00.000",
        end_time="00:05.000",
        keyframe_path="/tmp/frame.jpg",
        ocr_text=ocr_text or [],
    )


def _make_genai_mock(response_data: dict) -> MagicMock:
    """Build a mock genai module with Client returning structured JSON."""
    processing_state = SimpleNamespace(name="ACTIVE")
    uploaded_file = SimpleNamespace(state=processing_state, name="files/test123")
    response = SimpleNamespace(text=json.dumps(response_data))

    client = MagicMock()
    client.files.upload.return_value = uploaded_file
    client.files.get.return_value = uploaded_file
    client.models.generate_content.return_value = response

    genai_mock = MagicMock()
    genai_mock.Client.return_value = client
    return genai_mock


class TestIsResourceExhausted:
    def test_resource_exhausted_class_name(self):
        exc = type("ResourceExhausted", (Exception,), {})("quota")
        assert _is_resource_exhausted(exc)

    def test_429_in_message(self):
        exc = RuntimeError("HTTP 429 Too Many Requests")
        assert _is_resource_exhausted(exc)

    def test_quota_in_message(self):
        exc = RuntimeError("quota exceeded for model")
        assert _is_resource_exhausted(exc)

    def test_generic_error_not_exhausted(self):
        exc = RuntimeError("network failure")
        assert not _is_resource_exhausted(exc)


class TestMergeLlmIntoScenes:
    def test_merge_populates_analysis_and_flag(self):
        scenes = [_make_scene(0), _make_scene(1)]
        llm_scenes = [
            {"scene_id": 0, "llm_semantic_analysis": "Login page", "expected_ui_present": True},
            {"scene_id": 1, "llm_semantic_analysis": "Dashboard", "expected_ui_present": False},
        ]
        result = _merge_llm_into_scenes(scenes, llm_scenes)
        assert result[0].llm_semantic_analysis == "Login page"
        assert result[0].expected_ui_present is True
        assert result[1].expected_ui_present is False

    def test_merge_missing_scene_id_leaves_defaults(self):
        scenes = [_make_scene(0)]
        llm_scenes = [
            {"scene_id": 99, "llm_semantic_analysis": "irrelevant", "expected_ui_present": True}
        ]
        result = _merge_llm_into_scenes(scenes, llm_scenes)
        assert result[0].llm_semantic_analysis == ""
        assert result[0].expected_ui_present is None

    def test_merge_empty_llm_scenes(self):
        scenes = [_make_scene(0)]
        result = _merge_llm_into_scenes(scenes, [])
        assert result[0].llm_semantic_analysis == ""


class TestRunLlmRoute:
    def test_no_api_key_triggers_fallback(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        genai_mock = _make_genai_mock({"status": "PASS", "scenes": []})
        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            scenes = [_make_scene(0)]
            result = run_llm_route(
                file_path="/tmp/demo.mp4",
                scene_list=scenes,
                prompt="validate",
                output_dir=str(tmp_path),
            )
        assert result.llm_fallback is True
        assert result.model_used == "cv-only"

    def test_resource_exhausted_triggers_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        ResourceExhausted = type("ResourceExhausted", (Exception,), {})
        client = MagicMock()
        client.files.upload.side_effect = ResourceExhausted("quota exceeded")
        genai_mock = MagicMock()
        genai_mock.Client.return_value = client

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            result = run_llm_route(
                file_path="/tmp/demo.mp4",
                scene_list=[_make_scene(0)],
                prompt="validate",
                output_dir=str(tmp_path),
            )
        assert result.llm_fallback is True
        assert result.status == "PARTIAL"

    def test_structured_output_parsed_correctly(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        response_data = {
            "status": "PASS",
            "scenes": [
                {"scene_id": 0, "llm_semantic_analysis": "Looks good", "expected_ui_present": True}
            ],
        }
        genai_mock = _make_genai_mock(response_data)

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            scenes = [_make_scene(0, ocr_text=["Dashboard"])]
            result = run_llm_route(
                file_path="/tmp/demo.mp4",
                scene_list=scenes,
                prompt="validate",
                output_dir=str(tmp_path),
            )

        assert result.llm_fallback is False
        assert result.scenes[0].llm_semantic_analysis == "Looks good"
        assert result.scenes[0].expected_ui_present is True

    def test_check_only_uses_flash_lite(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        genai_mock = _make_genai_mock({"status": "PASS", "scenes": []})

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            with patch("aido.video.nodes.llm_route._call_generate") as mock_gen:
                mock_gen.return_value = SimpleNamespace(
                    text=json.dumps({"status": "PASS", "scenes": []})
                )
                run_llm_route(
                    file_path="/tmp/demo.mp4",
                    scene_list=[],
                    prompt="validate",
                    check_only=True,
                    output_dir=str(tmp_path),
                )
            call_args = mock_gen.call_args
            assert call_args is not None
            assert "flash-lite" in call_args.args[1]  # model arg

    def test_file_api_upload_called(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")
        genai_mock = _make_genai_mock({"status": "PASS", "scenes": []})
        client = genai_mock.Client.return_value

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            run_llm_route(
                file_path="/tmp/demo.mp4",
                scene_list=[],
                prompt="validate",
                output_dir=str(tmp_path),
            )

        client.files.upload.assert_called_once_with(file="/tmp/demo.mp4")

    def test_processing_poll_waits_for_active(self, tmp_path, monkeypatch):
        """PROCESSING state triggers sleep + retry until ACTIVE."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        processing_file = SimpleNamespace(
            state=SimpleNamespace(name="PROCESSING"), name="files/test"
        )
        active_file = SimpleNamespace(state=SimpleNamespace(name="ACTIVE"), name="files/test")
        response = SimpleNamespace(text=json.dumps({"status": "PASS", "scenes": []}))

        client = MagicMock()
        client.files.upload.return_value = processing_file
        client.files.get.return_value = active_file
        client.models.generate_content.return_value = response
        genai_mock = MagicMock()
        genai_mock.Client.return_value = client

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            with patch("aido.video.nodes.llm_route.time.sleep"):
                result = run_llm_route(
                    file_path="/tmp/demo.mp4",
                    scene_list=[],
                    prompt="validate",
                    output_dir=str(tmp_path),
                )

        client.files.get.assert_called()
        assert result.llm_fallback is False

    def test_generic_exception_triggers_fallback(self, tmp_path, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key")

        client = MagicMock()
        client.files.upload.side_effect = RuntimeError("network error")
        genai_mock = MagicMock()
        genai_mock.Client.return_value = client

        with patch("aido.video.nodes.llm_route._load_genai", return_value=genai_mock):
            result = run_llm_route(
                file_path="/tmp/demo.mp4",
                scene_list=[_make_scene(0)],
                prompt="validate",
                output_dir=str(tmp_path),
            )

        assert result.llm_fallback is True
