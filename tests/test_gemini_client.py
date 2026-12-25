"""Tests for aido.gemini.client — native Gemini auth fallback client."""

from __future__ import annotations

from aido.gemini.client import (
    _estimate_cost_usd,
    _resolve_model,
)

# ---------------------------------------------------------------------------
# _resolve_model
# ---------------------------------------------------------------------------


class TestResolveModel:
    def test_unknown_alias_passthrough(self):
        # Unrecognized aliases pass through as-is (no mapping, no thinking level)
        base, level = _resolve_model("totally-unknown-model")
        assert base == "totally-unknown-model"
        assert level is None

    def test_named_alias_deep_think(self):
        # deep-think resolves to Pro with HIGH thinking
        base, level = _resolve_model("deep-think")
        assert base == "gemini-3.1-pro-preview"
        assert level == "HIGH"

    def test_named_alias_pro(self):
        base, level = _resolve_model("pro")
        assert base == "gemini-3.1-pro-preview"
        assert level is None

    def test_named_alias_flash(self):
        base, level = _resolve_model("flash")
        assert base == "gemini-3-flash-preview"
        assert level is None

    def test_thinking_level_suffix_low(self):
        base, level = _resolve_model("gemini-3-flash-low")
        assert base == "gemini-3-flash-preview"
        assert level == "LOW"

    def test_thinking_level_suffix_high(self):
        base, level = _resolve_model("gemini-3.1-pro-high")
        assert base == "gemini-3.1-pro-preview"
        assert level == "HIGH"

    def test_raw_preview(self):
        base, level = _resolve_model("gemini-3-flash-preview")
        assert base == "gemini-3-flash-preview"
        assert level is None

    def test_non_3x_model_passthrough(self):
        base, level = _resolve_model("gemini-2.5-pro")
        assert base == "gemini-2.5-pro"
        assert level is None


# ---------------------------------------------------------------------------
# _estimate_cost_usd
# ---------------------------------------------------------------------------


class TestEstimateCost:
    def test_flash_cost(self):
        cost = _estimate_cost_usd("gemini-3-flash-preview", 1_000_000, 0)
        assert abs(cost - 0.10) < 0.001

    def test_pro_cost(self):
        cost = _estimate_cost_usd("gemini-3.1-pro-preview", 0, 1_000_000)
        assert abs(cost - 5.00) < 0.001

    def test_unknown_model_zero(self):
        cost = _estimate_cost_usd("gemini-unknown", 1_000_000, 1_000_000)
        assert cost == 0.0

    def test_no_tokens_zero(self):
        cost = _estimate_cost_usd("gemini-3.1-pro-preview", 0, 0)
        assert cost == 0.0
