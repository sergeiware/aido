"""Tests for aido video data models (T-01)."""

from aido.video.models import SceneSegment, VideoAnalysisState, VideoValidationResult


class TestSceneSegment:
    def test_required_fields(self):
        seg = SceneSegment(
            scene_id=0, start_time="00:00.000", end_time="00:05.000", keyframe_path="/tmp/f.jpg"
        )
        assert seg.scene_id == 0
        assert seg.start_time == "00:00.000"
        assert seg.end_time == "00:05.000"
        assert seg.keyframe_path == "/tmp/f.jpg"

    def test_defaults(self):
        seg = SceneSegment(scene_id=1, start_time="0", end_time="1", keyframe_path="x")
        assert seg.ocr_text == []
        assert seg.llm_semantic_analysis == ""
        assert seg.expected_ui_present is None

    def test_ocr_text_not_shared(self):
        a = SceneSegment(scene_id=0, start_time="0", end_time="1", keyframe_path="x")
        b = SceneSegment(scene_id=1, start_time="1", end_time="2", keyframe_path="y")
        a.ocr_text.append("text")
        assert b.ocr_text == [], "ocr_text lists must not be shared between instances"

    def test_expected_ui_present_true(self):
        seg = SceneSegment(
            scene_id=0, start_time="0", end_time="1", keyframe_path="x", expected_ui_present=True
        )
        assert seg.expected_ui_present is True

    def test_expected_ui_present_false(self):
        seg = SceneSegment(
            scene_id=0, start_time="0", end_time="1", keyframe_path="x", expected_ui_present=False
        )
        assert seg.expected_ui_present is False


class TestVideoValidationResult:
    def _make(self, **kwargs):
        defaults = {
            "video_path": "/tmp/demo.mp4",
            "status": "PASS",
            "llm_fallback": False,
            "scenes": [],
            "model_used": "gemini-2.5-flash",
            "output_path": "/tmp/out.md",
        }
        defaults.update(kwargs)
        return VideoValidationResult(**defaults)

    def test_pass_status(self):
        r = self._make(status="PASS")
        assert r.status == "PASS"
        assert r.llm_fallback is False

    def test_partial_status(self):
        r = self._make(status="PARTIAL", llm_fallback=True, model_used="cv-only")
        assert r.status == "PARTIAL"
        assert r.llm_fallback is True
        assert r.model_used == "cv-only"

    def test_fail_status(self):
        r = self._make(status="FAIL")
        assert r.status == "FAIL"

    def test_scenes_list(self):
        scene = SceneSegment(scene_id=0, start_time="0", end_time="1", keyframe_path="x")
        r = self._make(scenes=[scene])
        assert len(r.scenes) == 1
        assert r.scenes[0].scene_id == 0


class TestVideoAnalysisState:
    def _make(self, **kwargs):
        defaults = {
            "file_path": "/tmp/demo.mp4",
            "prompt": "validate",
            "use_paid_tier": False,
            "cv_only": False,
        }
        defaults.update(kwargs)
        return VideoAnalysisState(**defaults)

    def test_required_fields(self):
        s = self._make()
        assert s.file_path == "/tmp/demo.mp4"
        assert s.prompt == "validate"
        assert s.use_paid_tier is False
        assert s.cv_only is False

    def test_defaults(self):
        s = self._make()
        assert s.scene_list == []
        assert s.result is None

    def test_scene_list_not_shared(self):
        a = self._make()
        b = self._make()
        scene = SceneSegment(scene_id=0, start_time="0", end_time="1", keyframe_path="x")
        a.scene_list.append(scene)
        assert b.scene_list == [], "scene_list must not be shared between instances"

    def test_cv_only_flag(self):
        s = self._make(cv_only=True)
        assert s.cv_only is True

    def test_use_paid_tier_flag(self):
        s = self._make(use_paid_tier=True)
        assert s.use_paid_tier is True
