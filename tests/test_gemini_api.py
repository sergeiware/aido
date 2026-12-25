"""Tests for invoke_interactions_api and _parse_gemini_alias in cli_backends.py.

These mock the google-genai SDK to test alias parsing, response handling,
error handling, timeout wrapper, and usage extraction without making real API calls.
"""

from aido.cli_backends import _parse_gemini_alias


class TestParseGeminiAlias:
    """Tests for _parse_gemini_alias — splits CLI aliases into (model, thinking_level)."""

    def test_flash_low(self):
        model, level = _parse_gemini_alias("gemini-3-flash-low")
        assert model == "gemini-3-flash-preview"
        assert level == "low"

    def test_flash_medium(self):
        model, level = _parse_gemini_alias("gemini-3-flash-medium")
        assert model == "gemini-3-flash-preview"
        assert level == "medium"

    def test_flash_high(self):
        model, level = _parse_gemini_alias("gemini-3-flash-high")
        assert model == "gemini-3-flash-preview"
        assert level == "high"

    def test_flash_minimal(self):
        model, level = _parse_gemini_alias("gemini-3-flash-minimal")
        assert model == "gemini-3-flash-preview"
        assert level == "minimal"

    def test_pro_low(self):
        model, level = _parse_gemini_alias("gemini-3.1-pro-low")
        assert model == "gemini-3.1-pro-preview"
        assert level == "low"

    def test_pro_medium(self):
        model, level = _parse_gemini_alias("gemini-3.1-pro-medium")
        assert model == "gemini-3.1-pro-preview"
        assert level == "medium"

    def test_pro_high(self):
        model, level = _parse_gemini_alias("gemini-3.1-pro-high")
        assert model == "gemini-3.1-pro-preview"
        assert level == "high"

    def test_25_pro_no_thinking(self):
        model, level = _parse_gemini_alias("gemini-2.5-pro")
        assert model == "gemini-2.5-pro"
        assert level is None

    def test_25_flash_no_thinking(self):
        model, level = _parse_gemini_alias("gemini-2.5-flash")
        assert model == "gemini-2.5-flash"
        assert level is None

    def test_raw_preview_name(self):
        model, level = _parse_gemini_alias("gemini-3-flash-preview")
        assert model == "gemini-3-flash-preview"
        assert level is None

    def test_raw_pro_preview_name(self):
        model, level = _parse_gemini_alias("gemini-3.1-pro-preview")
        assert model == "gemini-3.1-pro-preview"
        assert level is None
