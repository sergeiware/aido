"""EnvValidate node — reject incompatible flag/platform combinations before processing."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from importlib.metadata import entry_points


class ConfigError(ValueError):
    """Raised when aido video configuration is invalid for the current environment."""


@dataclass
class VideoConfig:
    ocr: str = "auto"  # "auto" | "apple-vision" | "rapidocr" | "easyocr" | "tesseract"
    scene_detector: str = "pyscenedetect"  # "pyscenedetect" | "transnetv2" | "ffmpeg"
    ui_detection: bool = False
    use_paid_tier: bool = False
    cv_only: bool = False
    check_only: bool = False
    threshold: float = 3.0
    model: str = "gemini-2.5-flash"
    prompt: str = "Describe the UI flow and validate expected states"
    output: str | None = None


def _transnetv2_weights_present() -> bool:
    """Check if TransNetV2 weights file exists at the expected path."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("transnetv2")
        if spec is None:
            return False
        # weights bundled alongside the package
        import importlib.resources

        pkg_path = importlib.resources.files("transnetv2")
        weights = pkg_path / "weights" / "transnetv2-weights.index"
        return weights.is_file()
    except Exception:  # noqa: BLE001 — transnetv2 availability check failure returns False (model unavailable)
        return False


def validate_video_config(config: VideoConfig) -> None:
    """Validate config against the current runtime environment.

    Raises ConfigError with a human-readable message on the first incompatible combination.
    Environment auto-detection (macOS vs Linux) is applied to resolve 'auto' values.
    """
    system = platform.system()

    # Resolve OCR auto-dispatch
    if config.ocr == "auto":
        config.ocr = "apple-vision" if system == "Darwin" else "rapidocr"

    # Reject apple-vision on non-macOS
    if config.ocr == "apple-vision" and system != "Darwin":
        raise ConfigError(
            "apple-vision requires macOS. Use --ocr rapidocr (or easyocr / tesseract) on Linux."
        )

    # Reject TransNetV2 when weights are absent
    if config.scene_detector == "transnetv2" and not _transnetv2_weights_present():
        raise ConfigError(
            "TransNetV2 weights not found. "
            "Run: pip install transnetv2  or use --scene-detector pyscenedetect"
        )

    if config.ui_detection and not entry_points(group="console_scripts", name="yolo"):
        raise ConfigError(
            "--ui-detection requires the YOLO11 provider. "
            "Install it separately into the same Python environment or omit --ui-detection."
        )

    # Reject --use-paid-tier without GEMINI_API_KEY
    if config.use_paid_tier and not os.environ.get("GEMINI_API_KEY"):
        raise ConfigError(
            "--use-paid-tier requires GEMINI_API_KEY env var. "
            "Set it to your Google AI Studio API key."
        )
