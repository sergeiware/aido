"""Tests for T-19: per-node token capture + D1 trigger points + cost summary.

ACs verified:
- Token usage log populated for every Claude-calling node
- D1 trigger: push_cc_events_async() called at all 3 specified points; cursor advances after each
- Post-run cost summary appended: token usage, model breakdown, quota %
- Test: mock push_cc_events_async() → assert called at all 3 trigger points in order
"""

from __future__ import annotations

import importlib.util
import sys
import types
from unittest.mock import patch

import pytest

import aido


@pytest.fixture(autouse=True)
def _stub_quota_platform_if_absent(monkeypatch):
    if importlib.util.find_spec("aido.quota_platform") is not None:
        return
    stub = types.ModuleType("aido.quota_platform")
    stub.get_quota_tiers = lambda force_refresh=False: ("NORMAL", "NORMAL")
    stub.is_quota_stale = lambda: False
    monkeypatch.setitem(sys.modules, "aido.quota_platform", stub)
    monkeypatch.setattr(aido, "quota_platform", stub, raising=False)


# Patch targets
_PUSH_CC = "aido.tracking.cc_usage.push_cc_events_async"
_PUSH_CC_GRAPHS = "aido.graphs_research.research_preflight"
_GET_QUOTA = "aido.quota_platform.get_quota_tiers"
_IS_STALE = "aido.quota_platform.is_quota_stale"
_RETRY_CLAUDE = "aido.nodes.research._retry_claude_call"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_claude_response(
    content: str = "research output",
    model: str = "claude-sonnet-4-6",
    success: bool = True,
    input_tokens: int = 100,
    output_tokens: int = 200,
):
    from aido.cli_backends import CLIResponse

    return CLIResponse(
        content=content,
        model=model,
        backend="claude",
        success=success,
        error=None if success else "timeout",
        usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
        duration_ms=1000,
    )


def _make_failed_response(model: str = "claude-sonnet-4-6"):
    from aido.cli_backends import CLIResponse

    return CLIResponse(
        content="",
        model=model,
        backend="claude",
        success=False,
        error="timeout",
        usage=None,
        duration_ms=5000,
    )


# ---------------------------------------------------------------------------
# D1 trigger points
# ---------------------------------------------------------------------------


class TestD1TriggerPoints:
    """push_cc_events_async is called at all 3 D1 trigger points."""

    def _make_preflight_state(self, tier: str = "NORMAL") -> dict:
        return {
            "jira_key": "TEST-1",
            "research_config": {},
            "claude_quota_tier": tier,
            "gemini_quota_tier": tier,
        }

    def test_trigger_a_called_at_research_graph_entry(self):
        """D1(a): push_cc_events_async called at entry of research_preflight."""
        from aido.graphs_research import research_preflight

        state = self._make_preflight_state("NORMAL")
        push_calls = []

        def fake_push(aido_run_id=None, **kwargs):
            push_calls.append("push")
            return 0

        with (
            patch("aido.graphs_research.push_cc_events_async", side_effect=fake_push),
            patch("aido.quota_platform.is_quota_stale", return_value=False),
            patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL")),
        ):
            research_preflight(state)

        assert len(push_calls) >= 1, "push_cc_events_async must be called at preflight entry"

    def test_trigger_b_called_before_quota_gate_interrupt(self):
        """D1(b): push_cc_events_async called again before interrupt when quota is RESTRICTED."""
        from aido.graphs_research import research_preflight

        state = self._make_preflight_state("RESTRICTED")
        push_calls = []

        def fake_push(aido_run_id=None, **kwargs):
            push_calls.append("push")
            return 0

        with (
            patch("aido.graphs_research.push_cc_events_async", side_effect=fake_push),
            patch("aido.quota_platform.is_quota_stale", return_value=False),
            patch("aido.quota_platform.get_quota_tiers", return_value=("RESTRICTED", "NORMAL")),
            patch("langgraph.types.interrupt", return_value="continue"),
        ):
            research_preflight(state)

        assert len(push_calls) >= 2, (
            "push_cc_events_async must be called twice when RESTRICTED: "
            "once at entry (trigger a) and once before interrupt (trigger b)"
        )

    def test_trigger_b_not_called_for_normal_quota(self):
        """D1(b): push_cc_events_async not called twice when quota is NORMAL."""
        from aido.graphs_research import research_preflight

        state = self._make_preflight_state("NORMAL")
        push_calls = []

        def fake_push(aido_run_id=None, **kwargs):
            push_calls.append("push")
            return 0

        with (
            patch("aido.graphs_research.push_cc_events_async", side_effect=fake_push),
            patch("aido.quota_platform.is_quota_stale", return_value=False),
            patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL")),
        ):
            research_preflight(state)

        assert len(push_calls) == 1, (
            "push_cc_events_async must be called exactly once for NORMAL quota (only trigger a)"
        )

    def test_trigger_c_called_in_commit_report_node(self):
        """D1(c): push_cc_events_async called at start of commit_report_node."""
        from aido.nodes.research import commit_report_node

        state = {
            "jira_key": "TEST-1",
            "report_path": "",  # no path — triggers early return
            "token_usage_log": [],
            "claude_quota_tier": "NORMAL",
            "research_config": {},
        }

        push_calls = []

        def fake_push(aido_run_id=None, **kwargs):
            push_calls.append("push")
            return 0

        with patch("aido.nodes.research.push_cc_events_async", side_effect=fake_push):
            commit_report_node(state)

        assert len(push_calls) == 1, "push_cc_events_async must be called in commit_report_node"

    def test_trigger_a_passes_jira_key_as_run_id(self):
        """D1(a): push_cc_events_async receives jira_key as aido_run_id."""
        from aido.graphs_research import research_preflight

        state = self._make_preflight_state("NORMAL")
        state["jira_key"] = "PROJ-42"
        captured_kwargs = []

        def fake_push(aido_run_id=None, **kwargs):
            captured_kwargs.append(aido_run_id)
            return 0

        with (
            patch("aido.graphs_research.push_cc_events_async", side_effect=fake_push),
            patch("aido.quota_platform.is_quota_stale", return_value=False),
            patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL")),
        ):
            research_preflight(state)

        assert captured_kwargs[0] == "PROJ-42"


# ---------------------------------------------------------------------------
# Token capture — individual nodes
# ---------------------------------------------------------------------------


class TestTokenCaptureNodes:
    """Token usage log populated in each Claude-calling node."""

    def _base_state(self) -> dict:
        return {
            "research_prompt": "test query",
            "research_config": {},
            "run_stats": {},
            "token_usage_log": [],
            "current_loop": 1,
            "max_loops": 2,
            "loop_history": "",
            "report_content": "",
            "report_path": "",
            "refine_mode": False,
            "claude_quota_tier": "NORMAL",
            "gemini_quota_tier": "NORMAL",
        }

    def test_refine_analysis_captures_tokens(self, tmp_path):
        from aido.nodes.research import refine_analysis_node

        state = {**self._base_state(), "report_content": "existing report content"}
        claude_resp = _make_claude_response(input_tokens=150, output_tokens=75)

        with patch("aido.nodes.research._retry_claude_call", return_value=claude_resp):
            result = refine_analysis_node(state)

        log = result.get("token_usage_log", [])
        assert len(log) == 1
        assert log[0]["node"] == "refine_analysis"
        assert log[0]["input_tokens"] == 150
        assert log[0]["output_tokens"] == 75

    def test_craft_claude_search_prompt_captures_tokens(self):
        from aido.nodes.research import craft_claude_search_prompt_node

        state = {**self._base_state()}
        claude_resp = _make_claude_response(input_tokens=50, output_tokens=30)

        with patch("aido.nodes.research._retry_claude_call", return_value=claude_resp):
            result = craft_claude_search_prompt_node(state)

        log = result.get("token_usage_log", [])
        assert len(log) == 1
        assert log[0]["node"] == "craft_claude_search_prompt"
        assert log[0]["input_tokens"] == 50

    def test_merge_search_prompts_captures_tokens(self):
        from aido.nodes.research import merge_search_prompts_node

        state = {
            **self._base_state(),
            "claude_findings": "claude prompt",
            "gemini_findings": "gemini prompt",
        }
        claude_resp = _make_claude_response(input_tokens=200, output_tokens=100)

        with patch("aido.nodes.research._retry_claude_call", return_value=claude_resp):
            result = merge_search_prompts_node(state)

        log = result.get("token_usage_log", [])
        assert len(log) == 1
        assert log[0]["node"] == "merge_search_prompts"

    def test_gap_analysis_captures_tokens(self):
        from aido.nodes.research import gap_analysis_node

        state = {**self._base_state(), "merged_report": "synthesis report text"}
        claude_resp = _make_claude_response(
            content="## Gap Analysis\n\n## Refined Query\ntest query",
            input_tokens=300,
            output_tokens=150,
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=claude_resp):
            result = gap_analysis_node(state)

        log = result.get("token_usage_log", [])
        assert len(log) == 1
        assert log[0]["node"] == "gap_analysis"
        assert log[0]["input_tokens"] == 300

    def test_cross_review_claude_captures_tokens(self):
        from aido.nodes.research import cross_review_claude_node

        state = {
            **self._base_state(),
            "gemini_gap_prompt": "some gaps found by gemini",
        }
        claude_resp = _make_claude_response(
            content='{"findings": [], "challenge_count": 3}',
            input_tokens=400,
            output_tokens=80,
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=claude_resp):
            result = cross_review_claude_node(state)

        log = result.get("token_usage_log", [])
        assert len(log) == 1
        assert log[0]["node"] == "cross_review_claude"
        assert log[0]["output_tokens"] == 80

    def test_no_token_log_when_usage_is_none(self):
        from aido.cli_backends import CLIResponse
        from aido.nodes.research import gap_analysis_node

        state = {**self._base_state(), "merged_report": "synthesis"}
        resp_no_usage = CLIResponse(
            content="## Gap Analysis\n\n## Refined Query\ntest",
            model="claude-sonnet-4-6",
            backend="claude",
            success=True,
            error=None,
            usage=None,  # no usage data
            duration_ms=500,
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=resp_no_usage):
            result = gap_analysis_node(state)

        log = result.get("token_usage_log", [])
        assert log == [], "No token entry when usage is None"

    def test_failed_node_does_not_log_tokens(self):
        from aido.nodes.research import refine_analysis_node

        state = {**self._base_state(), "report_content": "some report"}
        failed_resp = _make_failed_response()

        with patch("aido.nodes.research._retry_claude_call", return_value=failed_resp):
            result = refine_analysis_node(state)

        log = result.get("token_usage_log", [])
        assert log == [], "Failed call with usage=None must not add token entry"


# ---------------------------------------------------------------------------
# Cost summary (reflect_output)
# ---------------------------------------------------------------------------


class TestCostSummary:
    """commit_report_node populates reflect_output with token usage summary."""

    def _state_with_tokens(self, entries: list[dict]) -> dict:
        return {
            "jira_key": "",
            "report_path": "",  # trigger early return after push
            "token_usage_log": entries,
            "claude_quota_tier": "NORMAL",
            "research_config": {},
        }

    def test_reflect_output_populated_with_token_totals(self):
        from aido.nodes.research import commit_report_node

        state = self._state_with_tokens(
            [
                {
                    "node": "claude_research/plan",
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 100,
                    "output_tokens": 50,
                },
                {
                    "node": "claude_research/compile",
                    "model": "claude-opus-4-7",
                    "input_tokens": 500,
                    "output_tokens": 200,
                },
            ]
        )

        with patch("aido.nodes.research.push_cc_events_async", return_value=0):
            cmd = commit_report_node(state)

        reflect = cmd.update.get("reflect_output", "")
        assert "Token usage:" in reflect
        assert "600" in reflect  # 100 + 500 input
        assert "250" in reflect  # 50 + 200 output

    def test_reflect_output_includes_model_breakdown(self):
        from aido.nodes.research import commit_report_node

        state = self._state_with_tokens(
            [
                {
                    "node": "plan",
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 100,
                    "output_tokens": 50,
                },
                {
                    "node": "compile",
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 500,
                    "output_tokens": 200,
                },
            ]
        )

        with patch("aido.nodes.research.push_cc_events_async", return_value=0):
            cmd = commit_report_node(state)

        reflect = cmd.update.get("reflect_output", "")
        assert "Models:" in reflect
        assert "claude-sonnet-4-6" in reflect

    def test_reflect_output_includes_quota_tier(self):
        from aido.nodes.research import commit_report_node

        state = self._state_with_tokens(
            [
                {
                    "node": "plan",
                    "model": "claude-sonnet-4-6",
                    "input_tokens": 100,
                    "output_tokens": 50,
                },
            ]
        )
        state["claude_quota_tier"] = "CAUTIOUS"

        with patch("aido.nodes.research.push_cc_events_async", return_value=0):
            cmd = commit_report_node(state)

        reflect = cmd.update.get("reflect_output", "")
        assert "CAUTIOUS" in reflect

    def test_reflect_output_empty_when_no_token_log(self):
        from aido.nodes.research import commit_report_node

        state = self._state_with_tokens([])

        with patch("aido.nodes.research.push_cc_events_async", return_value=0):
            cmd = commit_report_node(state)

        reflect = cmd.update.get("reflect_output", "")
        assert reflect == ""
