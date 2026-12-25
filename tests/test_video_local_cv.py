"""Tests for LocalCV node (T-03)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from aido.video.models import SceneSegment
from aido.video.nodes.local_cv import (
    _dhash,
    _hamming_distance,
    _seconds_to_timecode,
    _video_duration_seconds,
    run_local_cv,
)


def _make_synthetic_video(
    output_path: str, duration: float = 3.0, width: int = 320, height: int = 240
) -> bool:
    """Create a synthetic video with hard scene cuts using OpenCV (no ffmpeg CLI).

    Writes three solid-colour blocks of equal length separated by abrupt cuts, so
    PySceneDetect/ffmpeg scdet both have real scene boundaries to find.

    The video stack (``scenedetect[opencv]``) is an optional extra. When OpenCV is
    not installed, or no usable VideoWriter codec backend is available in this
    environment, the test is skipped with a clear reason rather than failing — it
    runs for real wherever the ``video`` extra is present (e.g. CI). Returns True
    on success (writes to ``output_path`` exactly, so callers read the same path).
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        pytest.skip("opencv (cv2) not installed — `video` extra absent")

    fps = 10.0
    # Try a few codecs on the caller's exact path; skip only if none open a writer.
    writer = None
    for fourcc_name in ("mp4v", "avc1", "MJPG", "XVID"):
        candidate = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*fourcc_name), fps, (width, height)
        )
        if candidate.isOpened():
            writer = candidate
            break
        candidate.release()
    if writer is None:
        pytest.skip("no working OpenCV VideoWriter codec available in this environment")
    try:
        colours = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR: red, green, blue
        frames_per_block = max(1, int((duration * fps) / len(colours)))
        for colour in colours:
            block = np.full((height, width, 3), colour, dtype=np.uint8)
            for _ in range(frames_per_block):
                writer.write(block)
    finally:
        writer.release()
    return Path(output_path).exists() and Path(output_path).stat().st_size > 0


class TestHelpers:
    def test_seconds_to_timecode(self):
        assert _seconds_to_timecode(0.0) == "00:00.000"
        assert _seconds_to_timecode(65.5) == "01:05.500"
        assert _seconds_to_timecode(3723.456) == "62:03.456"

    def test_hamming_distance_identical(self):
        assert _hamming_distance(0b1010, 0b1010) == 0

    def test_hamming_distance_all_different(self):
        assert _hamming_distance(0b1111, 0b0000) == 4

    def test_hamming_distance_one_bit(self):
        assert _hamming_distance(0b1000, 0b0000) == 1


class TestDHash:
    def test_dhash_returns_int(self, tmp_path):
        # Create a solid-colour PNG (all zeros → deterministic hash)
        try:
            import cv2
            import numpy as np
        except ImportError:
            pytest.skip("opencv not installed")

        img_path = str(tmp_path / "test.png")
        cv2.imwrite(img_path, np.zeros((100, 100, 3), dtype=np.uint8))
        h = _dhash(img_path)
        assert isinstance(h, int)

    def test_dhash_missing_file(self):
        h = _dhash("/nonexistent/path.jpg")
        assert h == 0

    def test_identical_images_same_hash(self, tmp_path):
        try:
            import cv2
            import numpy as np
        except ImportError:
            pytest.skip("opencv not installed")

        img_path = str(tmp_path / "a.png")
        cv2.imwrite(img_path, np.zeros((100, 100, 3), dtype=np.uint8))
        h1 = _dhash(img_path)
        h2 = _dhash(img_path)
        assert h1 == h2


class TestVideoDuration:
    def test_duration_of_synthetic_video(self, tmp_path):
        """_video_duration_seconds returns the real duration via OpenCV (no ffprobe)."""
        video_path = str(tmp_path / "dur.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"
        dur = _video_duration_seconds(video_path)
        assert 2.0 < dur < 4.0, f"expected ~3.0s, got {dur}"

    def test_duration_missing_file_returns_zero(self):
        assert _video_duration_seconds("/nonexistent/path.mp4") == 0.0


class TestTransNetV2NotImplemented:
    def test_transnetv2_raises_not_implemented(self):
        with pytest.raises(NotImplementedError, match="TransNetV2 not yet implemented"):
            run_local_cv("/nonexistent.mp4", scene_detector="transnetv2")


class TestRunLocalCV:
    def test_pyscenedetect_with_synthetic_video(self, tmp_path):
        """Integration test — create a real synthetic video and run PySceneDetect.

        OpenCV-backed end to end: synthetic video is written with cv2.VideoWriter and
        keyframes are extracted with cv2, so this exercises the full default path with
        no dependency on the system ffmpeg binary.
        """
        video_path = str(tmp_path / "test.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"

        segments = run_local_cv(video_path, scene_detector="pyscenedetect", tmpdir=str(tmp_path))

        # Must return at least one scene
        assert len(segments) >= 1
        for seg in segments:
            assert isinstance(seg, SceneSegment)
            assert seg.start_time != seg.end_time or seg.scene_id == 0

    def test_keyframe_files_exist_after_extraction(self, tmp_path):
        """Keyframe paths must point to real files after run (cv2 extraction)."""
        video_path = str(tmp_path / "test.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"

        segments = run_local_cv(video_path, tmpdir=str(tmp_path))
        # cv2-native extraction must produce a real keyframe file for at least one scene.
        assert any(seg.keyframe_path for seg in segments), "no keyframes extracted"
        for seg in segments:
            if seg.keyframe_path:
                assert Path(seg.keyframe_path).exists(), f"Keyframe {seg.keyframe_path} missing"

    def test_scene_segments_ordered(self, tmp_path):
        """scene_id must be monotonically increasing."""
        video_path = str(tmp_path / "test.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"

        segments = run_local_cv(video_path, tmpdir=str(tmp_path))
        ids = [seg.scene_id for seg in segments]
        assert ids == list(range(len(ids)))

    @pytest.mark.skipif(
        shutil.which("ffmpeg") is None,
        reason="scene_detector='ffmpeg' requires the ffmpeg binary (system dependency of "
        "this detector); provision ffmpeg to run this path",
    )
    def test_ffmpeg_detector_returns_segments(self, tmp_path):
        """FFmpeg scdet path returns at least one scene segment.

        This detector is intrinsically ffmpeg-backed, so the binary is required. The
        synthetic video itself is still created with cv2 (no ffmpeg CLI needed for setup).
        """
        video_path = str(tmp_path / "test.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"

        segments = run_local_cv(video_path, scene_detector="ffmpeg", tmpdir=str(tmp_path))
        assert len(segments) >= 1

    def test_ffmpeg_detector_fails_loud_without_binary(self, tmp_path, monkeypatch):
        """The ffmpeg detector raises a clear RuntimeError when the binary is absent.

        Guards against silent degradation (empty segments) when ffmpeg is missing.
        """
        from aido.video.nodes import local_cv

        video_path = str(tmp_path / "test.mp4")
        assert _make_synthetic_video(video_path, duration=3.0), "cv2 synthetic video write failed"

        def _no_ffmpeg(*args, **kwargs):
            raise FileNotFoundError("ffmpeg")

        monkeypatch.setattr(local_cv.subprocess, "run", _no_ffmpeg)
        with pytest.raises(RuntimeError, match="ffmpeg binary is required"):
            run_local_cv(video_path, scene_detector="ffmpeg", tmpdir=str(tmp_path))
