"""Tests for OutputWriter node (T-07 / used by --cv-only path)."""

from __future__ import annotations

import json
from pathlib import Path

from aido.video.models import SceneSegment, VideoValidationResult
from aido.video.nodes.output_writer import _compute_status, write_output


def _scene(scene_id: int, expected: bool | None = None) -> SceneSegment:
    return SceneSegment(
        scene_id=scene_id,
        start_time="00:00.000",
        end_time="00:05.000",
        keyframe_path="/tmp/frame.jpg",
        ocr_text=["Sample text"],
        llm_semantic_analysis="UI looks correct" if expected is not None else "",
        expected_ui_present=expected,
    )


class TestComputeStatus:
    def test_partial_when_llm_fallback(self):
        assert _compute_status([_scene(0, True)], llm_fallback=True) == "PARTIAL"

    def test_partial_when_no_evaluated_scenes(self):
        assert _compute_status([_scene(0, None)], llm_fallback=False) == "PARTIAL"

    def test_pass_when_all_pass(self):
        scenes = [_scene(0, True), _scene(1, True)]
        assert _compute_status(scenes, llm_fallback=False) == "PASS"

    def test_fail_when_any_fail(self):
        scenes = [_scene(0, True), _scene(1, False)]
        assert _compute_status(scenes, llm_fallback=False) == "FAIL"

    def test_fail_when_all_fail(self):
        scenes = [_scene(0, False), _scene(1, False)]
        assert _compute_status(scenes, llm_fallback=False) == "FAIL"


class TestWriteOutput:
    def test_files_created(self, tmp_path):
        scenes = [_scene(0, None)]
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=scenes,
            model_used="cv-only",
            llm_fallback=True,
            output_dir=str(tmp_path),
        )
        md_path = Path(result.output_path)
        json_path = md_path.with_suffix(".json")
        assert md_path.exists(), "Markdown file must exist"
        assert json_path.exists(), "JSON sidecar must exist"

    def test_status_partial_for_cv_only(self, tmp_path):
        scenes = [_scene(0, None)]
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=scenes,
            model_used="cv-only",
            llm_fallback=True,
            output_dir=str(tmp_path),
        )
        assert result.status == "PARTIAL"
        assert result.llm_fallback is True
        assert result.model_used == "cv-only"

    def test_markdown_contains_required_sections(self, tmp_path):
        scenes = [_scene(0, None)]
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=scenes,
            model_used="cv-only",
            llm_fallback=True,
            output_dir=str(tmp_path),
        )
        md = Path(result.output_path).read_text()
        assert "video_path:" in md
        assert "model:" in md
        assert "status:" in md
        assert "Scene 0" in md
        assert "Sample text" in md

    def test_json_parses_to_valid_structure(self, tmp_path):
        scenes = [_scene(0, True), _scene(1, False)]
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=scenes,
            model_used="gemini-2.5-flash",
            llm_fallback=False,
            output_dir=str(tmp_path),
        )
        json_path = Path(result.output_path).with_suffix(".json")
        data = json.loads(json_path.read_text())
        assert data["status"] == "FAIL"
        assert data["model_used"] == "gemini-2.5-flash"
        assert len(data["scenes"]) == 2

    def test_output_dir_created_if_absent(self, tmp_path):
        nested = str(tmp_path / "deep" / "nested" / "dir")
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=[_scene(0)],
            model_used="cv-only",
            llm_fallback=True,
            output_dir=nested,
        )
        assert Path(result.output_path).exists()

    def test_output_path_contains_basename(self, tmp_path):
        result = write_output(
            video_path="/recordings/my_demo.mp4",
            scenes=[_scene(0)],
            model_used="cv-only",
            llm_fallback=True,
            output_dir=str(tmp_path),
        )
        assert "my_demo" in result.output_path

    def test_result_is_video_validation_result(self, tmp_path):
        result = write_output(
            video_path="/tmp/demo.mp4",
            scenes=[_scene(0)],
            model_used="cv-only",
            llm_fallback=True,
            output_dir=str(tmp_path),
        )
        assert isinstance(result, VideoValidationResult)
