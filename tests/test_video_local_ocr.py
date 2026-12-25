"""Tests for LocalOCR node (T-04)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from aido.video.models import SceneSegment
from aido.video.nodes.local_ocr import run_local_ocr


def _make_scene(scene_id: int = 0, keyframe_path: str = "/tmp/frame.jpg") -> SceneSegment:
    return SceneSegment(
        scene_id=scene_id,
        start_time="00:00.000",
        end_time="00:05.000",
        keyframe_path=keyframe_path,
    )


def _run_with_mock(
    engine: str, return_value: list[str], scenes: list[SceneSegment]
) -> list[SceneSegment]:
    """Run run_local_ocr with _dispatch_ocr mocked to return `return_value`."""
    with patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=return_value):
        with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
            result = run_local_ocr(scenes, ocr_engine=engine)
    return result


class TestOCRDispatch:
    def test_apple_vision_ocr_text_populated(self):
        scenes = [_make_scene()]
        result = _run_with_mock("apple-vision", ["Login button", "Submit"], scenes)
        assert result[0].ocr_text == ["Login button", "Submit"]

    def test_rapidocr_ocr_text_populated(self):
        scenes = [_make_scene()]
        result = _run_with_mock("rapidocr", ["Menu", "Dashboard"], scenes)
        assert result[0].ocr_text == ["Menu", "Dashboard"]

    def test_easyocr_ocr_text_populated(self):
        scenes = [_make_scene()]
        result = _run_with_mock("easyocr", ["Bonjour", "Submit"], scenes)
        assert result[0].ocr_text == ["Bonjour", "Submit"]

    def test_tesseract_ocr_text_populated(self):
        scenes = [_make_scene()]
        result = _run_with_mock("tesseract", ["Hello world"], scenes)
        assert result[0].ocr_text == ["Hello world"]

    def test_dispatch_called_with_correct_engine_and_path(self):
        scenes = [_make_scene(keyframe_path="/tmp/frame.jpg")]
        with patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=[]) as mock_dispatch:
            with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
                run_local_ocr(scenes, ocr_engine="rapidocr")
        mock_dispatch.assert_called_once_with("rapidocr", "/tmp/frame.jpg")

    def test_unknown_engine_raises(self):
        scenes = [_make_scene()]
        with pytest.raises(ValueError, match="Unknown OCR engine"):
            run_local_ocr(scenes, ocr_engine="magic-ocr")


class TestAutoDispatch:
    def test_auto_resolves_to_apple_vision_on_macos(self):
        scenes = [_make_scene()]
        with patch("platform.system", return_value="Darwin"):
            with patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=["text"]) as m:
                with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
                    run_local_ocr(scenes, ocr_engine="auto")
        m.assert_called_once_with("apple-vision", "/tmp/frame.jpg")

    def test_auto_resolves_to_rapidocr_on_linux(self):
        scenes = [_make_scene()]
        with patch("platform.system", return_value="Linux"):
            with patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=["text"]) as m:
                with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
                    run_local_ocr(scenes, ocr_engine="auto")
        m.assert_called_once_with("rapidocr", "/tmp/frame.jpg")


class TestEdgeCases:
    def test_empty_keyframe_path_skipped(self):
        scene = _make_scene(keyframe_path="")
        result = _run_with_mock("rapidocr", ["should not appear"], [scene])
        assert result[0].ocr_text == []

    def test_multiple_scenes_all_populated(self):
        scenes = [_make_scene(0, "/tmp/f0.jpg"), _make_scene(1, "/tmp/f1.jpg")]
        with patch("aido.video.nodes.local_ocr._dispatch_ocr", side_effect=[["A"], ["B"]]) as m:
            with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
                result = run_local_ocr(scenes, ocr_engine="rapidocr")
        assert result[0].ocr_text == ["A"]
        assert result[1].ocr_text == ["B"]
        assert m.call_count == 2

    def test_ocr_exception_yields_empty_list(self):
        scenes = [_make_scene()]
        with patch("aido.video.nodes.local_ocr._dispatch_ocr", side_effect=RuntimeError("crash")):
            with patch("aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p):
                result = run_local_ocr(scenes, ocr_engine="rapidocr")
        assert result[0].ocr_text == []

    def test_preprocessing_called_when_enabled(self):
        scenes = [_make_scene()]
        with (
            patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=[]),
            patch(
                "aido.video.nodes.local_ocr._preprocess_frame", side_effect=lambda p: p
            ) as mock_pp,
        ):
            run_local_ocr(scenes, ocr_engine="rapidocr", preprocess=True)
        mock_pp.assert_called_once()

    def test_preprocessing_skipped_when_disabled(self):
        scenes = [_make_scene()]
        with patch("aido.video.nodes.local_ocr._dispatch_ocr", return_value=[]):
            with patch("aido.video.nodes.local_ocr._preprocess_frame") as mock_pp:
                run_local_ocr(scenes, ocr_engine="rapidocr", preprocess=False)
        mock_pp.assert_not_called()
