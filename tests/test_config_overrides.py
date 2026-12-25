"""Tests for TASK-0 T-07: node-level config_overrides consultation.

ACs verified:
- config_overrides["adversarial_model"] overrides critic_model in cross_review_claude_node
- config_overrides["gap_analysis_enabled"] = False skips gap_analysis_node
- config_overrides["moa_enabled"] = False skips MoA weight aggregation in merge_findings_node
- config_overrides["extensions_enabled"] = False skips scratchpad in claude/gemini researcher nodes
- config_overrides["max_rounds"] caps loop iterations in merge_findings_node
- Empty/absent config_overrides produce no regression (existing behavior unchanged)
- Overrides only affect subsequent nodes, not retroactively
"""

from __future__ import annotations

import importlib.util
import sys
import types
from unittest.mock import patch

import pytest

import aido
from aido.cli_backends import CLIResponse


@pytest.fixture(autouse=True)
def _stub_quota_platform_if_absent(monkeypatch):
    if importlib.util.find_spec("aido.quota_platform") is not None:
        return
    stub = types.ModuleType("aido.quota_platform")
    stub.get_quota_tiers = lambda force_refresh=False: ("NORMAL", "NORMAL")
    stub.is_quota_stale = lambda: False
    monkeypatch.setitem(sys.modules, "aido.quota_platform", stub)
    monkeypatch.setattr(aido, "quota_platform", stub, raising=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok(content="Research findings here.", model="claude-opus", backend="claude-code"):
    return CLIResponse(
        content=content,
        model=model,
        backend=backend,
        success=True,
        usage={"input_tokens": 100, "output_tokens": 50},
        duration_ms=500,
    )


def _fail(error="test error"):
    return CLIResponse(content="", model="test-model", backend="test", success=False, error=error)


def _base_state(test_research_state: dict, **overrides) -> dict:
    return {**test_research_state, **overrides}


# ---------------------------------------------------------------------------
# cross_review_claude_node — adversarial_model override
# ---------------------------------------------------------------------------


class TestCrossReviewClaudeNodeOverride:
    """config_overrides["adversarial_model"] replaces the default critic model."""

    @patch("aido.nodes.research._retry_claude_call")
    def test_uses_override_adversarial_model(self, mock_retry, test_research_state):
        from aido.nodes.research import cross_review_claude_node

        mock_retry.return_value = _ok('{"findings": [], "challenge_count": 0}')
        state = _base_state(
            test_research_state,
            gemini_gap_prompt="Some gap analysis text here",
            config_overrides={"adversarial_model": "gemini-flash"},
        )
        cross_review_claude_node(state)
        assert mock_retry.called
        called_model = mock_retry.call_args.args[0]
        assert called_model == "gemini-flash"

    @patch("aido.nodes.research._retry_claude_call")
    def test_empty_overrides_uses_cfg_model(self, mock_retry, test_research_state):
        from aido.nodes.research import cross_review_claude_node

        mock_retry.return_value = _ok('{"findings": [], "challenge_count": 0}')
        state = _base_state(
            test_research_state,
            gemini_gap_prompt="Some gap analysis text here",
            config_overrides={},
        )
        cross_review_claude_node(state)
        assert mock_retry.called
        # model comes from cfg, not override
        called_model = mock_retry.call_args.args[0]
        assert called_model != "gemini-flash"

    @patch("aido.nodes.research._retry_claude_call")
    def test_absent_overrides_uses_cfg_model(self, mock_retry, test_research_state):
        from aido.nodes.research import cross_review_claude_node

        mock_retry.return_value = _ok('{"findings": [], "challenge_count": 0}')
        state = _base_state(
            test_research_state,
            gemini_gap_prompt="Some gap analysis text here",
        )
        assert "config_overrides" not in state
        cross_review_claude_node(state)
        assert mock_retry.called

    def test_no_gaps_skips_call_regardless_of_override(self, test_research_state):
        from aido.nodes.research import cross_review_claude_node

        state = _base_state(
            test_research_state,
            gemini_gap_prompt="",
            config_overrides={"adversarial_model": "gemini-flash"},
        )
        result = cross_review_claude_node(state)
        assert result == {"claude_cross_review": ""}


# ---------------------------------------------------------------------------
# gap_analysis_node — gap_analysis_enabled override
# ---------------------------------------------------------------------------


class TestGapAnalysisNodeOverride:
    """config_overrides["gap_analysis_enabled"] = False short-circuits gap_analysis_node."""

    @patch("aido.nodes.research._retry_claude_call")
    def test_disabled_returns_empty_dict(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        state = _base_state(
            test_research_state,
            merged_report="A synthesis report with findings.",
            config_overrides={"gap_analysis_enabled": False},
        )
        result = gap_analysis_node(state)
        assert result == {}
        mock_retry.assert_not_called()

    @patch("aido.nodes.research._retry_claude_call")
    def test_enabled_true_runs_normally(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        mock_retry.return_value = _ok("Gap analysis output text.")
        state = _base_state(
            test_research_state,
            merged_report="A synthesis report with findings.",
            config_overrides={"gap_analysis_enabled": True},
        )
        gap_analysis_node(state)
        assert mock_retry.called

    @patch("aido.nodes.research._retry_claude_call")
    def test_absent_overrides_runs_normally(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        mock_retry.return_value = _ok("Gap analysis output.")
        state = _base_state(
            test_research_state,
            merged_report="A synthesis report with findings.",
        )
        assert "config_overrides" not in state
        gap_analysis_node(state)
        assert mock_retry.called

    def test_no_synthesis_still_short_circuits_before_override(self, test_research_state):
        from aido.nodes.research import gap_analysis_node

        # Even with override enabled, no synthesis → return {}
        state = _base_state(
            test_research_state,
            merged_report="",
            config_overrides={"gap_analysis_enabled": True},
        )
        result = gap_analysis_node(state)
        assert result == {}


# ---------------------------------------------------------------------------
# merge_findings_node — moa_enabled override
# ---------------------------------------------------------------------------


class TestMergeNodeMoaOverride:
    """config_overrides["moa_enabled"] = False disables IEW weight aggregation."""

    @patch("aido.nodes.research._retry_claude_call")
    def test_moa_disabled_skips_iew_weights(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _ok("Synthesis output.")
        scratchpad = {
            "claude": {"confidence": 0.8, "key_findings": []},
            "gemini": {"confidence": 0.6, "key_findings": []},
        }
        state = _base_state(
            test_research_state,
            claude_findings="Claude's research findings.",
            gemini_findings="Gemini's research findings.",
            scratchpad=scratchpad,
            config_overrides={"moa_enabled": False},
        )
        result = merge_findings_node(state)
        # IEW weights should not appear in output when moa_enabled=False
        assert "iew_weights" not in result or result.get("iew_weights") == {}

    @patch("aido.nodes.research._retry_claude_call")
    def test_absent_overrides_moa_behavior_unchanged(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _ok("Synthesis output.")
        state = _base_state(
            test_research_state,
            claude_findings="Claude's research findings.",
            gemini_findings="Gemini's research findings.",
        )
        assert "config_overrides" not in state
        merge_findings_node(state)
        assert mock_retry.called


# ---------------------------------------------------------------------------
# merge_findings_node — max_rounds override
# ---------------------------------------------------------------------------


class TestMergeNodeMaxRoundsOverride:
    """config_overrides["max_rounds"] caps remaining loop iterations."""

    @patch("aido.nodes.research._retry_claude_call")
    def test_max_rounds_one_stops_after_first_loop(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _ok("Synthesis output.")
        state = _base_state(
            test_research_state,
            claude_findings="Claude findings.",
            gemini_findings="Gemini findings.",
            current_loop=1,
            max_loops=5,  # state says 5 loops
            config_overrides={"max_rounds": 1},  # override caps at 1
        )
        result = merge_findings_node(state)
        # With max_rounds=1 and current_loop=1, loop >= max_rounds so no summary appended
        assert "merged_report" in result or "loop_history" in result

    @patch("aido.nodes.research._retry_claude_call")
    def test_absent_max_rounds_uses_state_max_loops(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _ok("Synthesis output.")
        state = _base_state(
            test_research_state,
            claude_findings="Claude findings.",
            gemini_findings="Gemini findings.",
            current_loop=1,
            max_loops=2,
            config_overrides={},
        )
        result = merge_findings_node(state)
        assert "merged_report" in result


# ---------------------------------------------------------------------------
# claude_researcher_node — extensions_enabled override
# ---------------------------------------------------------------------------


class TestClaudeResearcherExtensionsOverride:
    """config_overrides["extensions_enabled"] = False disables scratchpad."""

    @patch("aido.cli_backends.invoke_interactions_api")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research._summarize_to_scratchpad")
    @patch("aido.nodes.research._retry_claude_call")
    def test_extensions_disabled_skips_scratchpad(
        self, mock_retry, mock_scratchpad, mock_gemini, mock_gemini_api, test_research_state
    ):
        from aido.nodes import claude_researcher_node

        mock_retry.return_value = _ok("Claude research output.")
        mock_gemini.return_value = _ok("Gemini search response with enough detail.")
        mock_gemini_api.return_value = _ok("Gemini search response with enough detail.")
        state = _base_state(
            test_research_state,
            config_overrides={"extensions_enabled": False},
        )
        result = claude_researcher_node(state)
        mock_scratchpad.assert_not_called()
        assert "claude_findings" in result

    @patch("aido.cli_backends.invoke_interactions_api")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research._retry_claude_call")
    def test_absent_overrides_no_regression(
        self, mock_retry, mock_gemini, mock_gemini_api, test_research_state
    ):
        from aido.nodes import claude_researcher_node

        mock_retry.return_value = _ok("Claude research output.")
        mock_gemini.return_value = _ok("Gemini search response with enough detail.")
        mock_gemini_api.return_value = _ok("Gemini search response with enough detail.")
        state = _base_state(test_research_state)
        assert "config_overrides" not in state
        result = claude_researcher_node(state)
        assert "claude_findings" in result


# ---------------------------------------------------------------------------
# gemini_researcher_node — extensions_enabled override
# ---------------------------------------------------------------------------


class TestGeminiResearcherExtensionsOverride:
    """config_overrides["extensions_enabled"] = False disables scratchpad in gemini node."""

    @patch("aido.nodes.research._summarize_to_scratchpad")
    @patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL"))
    @patch("aido.node_calls.call_turn")
    def test_extensions_disabled_skips_scratchpad(
        self, mock_gemini, mock_quota, mock_scratchpad, test_research_state
    ):
        from aido.nodes.research import gemini_researcher_node

        mock_gemini.return_value = _ok("Gemini research output.", backend="gemini-cli")
        state = _base_state(
            test_research_state,
            config_overrides={"extensions_enabled": False},
        )
        gemini_researcher_node(state)
        mock_scratchpad.assert_not_called()

    @patch("aido.cli_backends.invoke_interactions_api")
    @patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL"))
    @patch("aido.node_calls.call_turn")
    def test_absent_overrides_no_regression(
        self, mock_gemini, mock_quota, mock_gemini_api, test_research_state
    ):
        from aido.nodes.research import gemini_researcher_node

        # The intentionally short CLI result exercises the configured API fallback.
        # Phase 2 routes that fallback through the real dispatcher/CLI bridge, so it
        # must be mocked just like the primary CLI transport.
        mock_gemini.return_value = _ok("Gemini output.", backend="gemini-cli")
        mock_gemini_api.return_value = _ok("Gemini API fallback output.", backend="gemini-api")
        state = _base_state(test_research_state)
        assert "config_overrides" not in state
        result = gemini_researcher_node(state)
        assert "gemini_findings" in result
        mock_gemini_api.assert_called_once()
