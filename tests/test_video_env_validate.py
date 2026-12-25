"""Tests for EnvValidate node — validate_video_config() (T-02)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from aido.video.nodes.env_validate import ConfigError, VideoConfig, validate_video_config


def _cfg(**kwargs) -> VideoConfig:
    """Build a VideoConfig with safe defaults for testing."""
    defaults = {
        "ocr": "rapidocr",
        "scene_detector": "pyscenedetect",
        "ui_detection": False,
        "use_paid_tier": False,
    }
    defaults.update(kwargs)
    return VideoConfig(**defaults)


class TestOCRValidation:
    def test_apple_vision_rejected_on_linux(self):
        cfg = _cfg(ocr="apple-vision")
        with patch("platform.system", return_value="Linux"):
            with pytest.raises(ConfigError, match="apple-vision requires macOS"):
                validate_video_config(cfg)

    def test_apple_vision_accepted_on_macos(self):
        cfg = _cfg(ocr="apple-vision")
        with patch("platform.system", return_value="Darwin"):
            validate_video_config(cfg)  # must not raise

    def test_rapidocr_accepted_on_linux(self):
        cfg = _cfg(ocr="rapidocr")
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise

    def test_rapidocr_accepted_on_macos(self):
        cfg = _cfg(ocr="rapidocr")
        with patch("platform.system", return_value="Darwin"):
            validate_video_config(cfg)  # must not raise

    def test_auto_resolves_to_apple_vision_on_macos(self):
        cfg = _cfg(ocr="auto")
        with patch("platform.system", return_value="Darwin"):
            validate_video_config(cfg)
        assert cfg.ocr == "apple-vision"

    def test_auto_resolves_to_rapidocr_on_linux(self):
        cfg = _cfg(ocr="auto")
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)
        assert cfg.ocr == "rapidocr"


class TestSceneDetectorValidation:
    def test_transnetv2_rejected_when_weights_absent(self):
        cfg = _cfg(scene_detector="transnetv2")
        with (
            patch("platform.system", return_value="Linux"),
            patch(
                "aido.video.nodes.env_validate._transnetv2_weights_present",
                return_value=False,
            ),
            pytest.raises(ConfigError, match="TransNetV2 weights not found"),
        ):
            validate_video_config(cfg)

    def test_transnetv2_accepted_when_weights_present(self):
        cfg = _cfg(scene_detector="transnetv2")
        with (
            patch("platform.system", return_value="Linux"),
            patch(
                "aido.video.nodes.env_validate._transnetv2_weights_present",
                return_value=True,
            ),
        ):
            validate_video_config(cfg)  # must not raise

    def test_pyscenedetect_always_accepted(self):
        cfg = _cfg(scene_detector="pyscenedetect")
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise

    def test_ffmpeg_always_accepted(self):
        cfg = _cfg(scene_detector="ffmpeg")
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise


class TestUIDetectionValidation:
    def test_ui_detection_rejected_without_provider(self):
        cfg = _cfg(ui_detection=True)
        with patch("platform.system", return_value="Linux"):
            with patch("aido.video.nodes.env_validate.entry_points", return_value=()):
                with pytest.raises(ConfigError, match="Install it separately"):
                    validate_video_config(cfg)

    def test_ui_detection_accepted_with_provider(self, tmp_path, monkeypatch):
        provider = tmp_path / "fixture_provider-1.0.dist-info"
        provider.mkdir()
        (provider / "entry_points.txt").write_text(
            "[console_scripts]\nyolo = fixture_provider:main\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))

        cfg = _cfg(ui_detection=True)
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)


class TestPaidTierValidation:
    def test_paid_tier_rejected_without_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = _cfg(use_paid_tier=True)
        with patch("platform.system", return_value="Linux"):
            with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
                validate_video_config(cfg)

    def test_paid_tier_accepted_with_api_key(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-abc")
        cfg = _cfg(use_paid_tier=True)
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise

    def test_no_paid_tier_does_not_require_api_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = _cfg(use_paid_tier=False)
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise


class TestValidCombinations:
    def test_valid_macos_config(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "key")
        cfg = VideoConfig(ocr="apple-vision", scene_detector="pyscenedetect", use_paid_tier=True)
        with patch("platform.system", return_value="Darwin"):
            validate_video_config(cfg)  # must not raise

    def test_valid_linux_config(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        cfg = VideoConfig(ocr="rapidocr", scene_detector="pyscenedetect", use_paid_tier=False)
        with patch("platform.system", return_value="Linux"):
            validate_video_config(cfg)  # must not raise
