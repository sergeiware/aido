"""Unit tests for FrameTimecode seconds extraction in local_cv."""

from __future__ import annotations

import sys
import types

from aido.video.nodes.local_cv import _detect_scenes_pyscenedetect


class _FakeTimecode:
    def __init__(self, seconds: float) -> None:
        self._seconds = seconds

    def get_seconds(self) -> float:
        return self._seconds


def test_given_pyscenedetect_frametimecode_with_get_seconds_only_when_detecting_scenes_then_seconds_returned(
    monkeypatch,
) -> None:
    class _FakeVideo:
        duration = _FakeTimecode(12.5)

    class _FakeSceneManager:
        def add_detector(self, _detector) -> None:
            pass

        def detect_scenes(self, _video) -> None:
            pass

        def get_scene_list(self):
            return [
                (_FakeTimecode(0.0), _FakeTimecode(4.25)),
                (_FakeTimecode(4.25), _FakeTimecode(12.5)),
            ]

    fake_scenedetect = types.ModuleType("scenedetect")
    fake_scenedetect.SceneManager = _FakeSceneManager
    fake_scenedetect.open_video = lambda _path: _FakeVideo()
    fake_detectors = types.ModuleType("scenedetect.detectors")
    fake_detectors.AdaptiveDetector = lambda adaptive_threshold=0.0: object()

    monkeypatch.setitem(sys.modules, "scenedetect", fake_scenedetect)
    monkeypatch.setitem(sys.modules, "scenedetect.detectors", fake_detectors)

    assert _detect_scenes_pyscenedetect("dummy.mp4", 3.0) == [(0.0, 4.25), (4.25, 12.5)]


def test_given_single_scene_video_with_get_seconds_only_when_detecting_scenes_then_duration_returned(
    monkeypatch,
) -> None:
    class _FakeVideo:
        duration = _FakeTimecode(9.5)

    class _FakeSceneManager:
        def add_detector(self, _detector) -> None:
            pass

        def detect_scenes(self, _video) -> None:
            pass

        def get_scene_list(self):
            return []

    fake_scenedetect = types.ModuleType("scenedetect")
    fake_scenedetect.SceneManager = _FakeSceneManager
    fake_scenedetect.open_video = lambda _path: _FakeVideo()
    fake_detectors = types.ModuleType("scenedetect.detectors")
    fake_detectors.AdaptiveDetector = lambda adaptive_threshold=0.0: object()

    monkeypatch.setitem(sys.modules, "scenedetect", fake_scenedetect)
    monkeypatch.setitem(sys.modules, "scenedetect.detectors", fake_detectors)

    assert _detect_scenes_pyscenedetect("dummy.mp4", 3.0) == [(0.0, 9.5)]
