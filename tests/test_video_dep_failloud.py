"""Video optional-dependency fail-loud guards.

scenedetect / rapidocr_onnxruntime are optional (the `video` extra) and lazily
imported inside the CV/OCR nodes. When absent they must raise an actionable
RuntimeError that names the install path — not a bare ModuleNotFoundError and
never a silent no-op.

The fail-loud path is exercised unconditionally by forcing the lazy import to
fail (``sys.modules[name] = None`` makes ``import name`` raise ImportError),
so these tests run whether or not the optional dep happens to be installed in
the current environment — no environment-dependent skips.
"""

import sys

import pytest


def test_pyscenedetect_missing_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "scenedetect", None)
    monkeypatch.setitem(sys.modules, "scenedetect.detectors", None)

    from aido.video.nodes.local_cv import _detect_scenes_pyscenedetect

    with pytest.raises(RuntimeError) as exc:
        _detect_scenes_pyscenedetect("/nonexistent.mp4", 0.5)
    msg = str(exc.value)
    assert "video" in msg.lower()  # names the extra
    assert "install" in msg.lower()  # gives the fix


def test_rapidocr_missing_raises_actionable_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)

    from aido.video.nodes.local_ocr import _ocr_rapidocr

    with pytest.raises(RuntimeError) as exc:
        _ocr_rapidocr("/nonexistent.jpg")
    msg = str(exc.value)
    assert "video" in msg.lower()
    assert "install" in msg.lower()
