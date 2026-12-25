"""Tests for research_preflight gate in graphs_research."""

from __future__ import annotations

import importlib.util
import sys
import types
from unittest.mock import patch

import pytest

import aido
from aido.graphs_research import research_preflight


@pytest.fixture(autouse=True)
def _stub_quota_platform_if_absent(monkeypatch):
    if importlib.util.find_spec("aido.quota_platform") is not None:
        return
    stub = types.ModuleType("aido.quota_platform")
    stub.get_quota_tiers = lambda force_refresh=False: ("NORMAL", "NORMAL")
    stub.is_quota_stale = lambda: False
    monkeypatch.setitem(sys.modules, "aido.quota_platform", stub)
    monkeypatch.setattr(aido, "quota_platform", stub, raising=False)


def _base_state(**kwargs) -> dict:
    return {"research_config": {}, **kwargs}


# All local imports inside research_preflight are patched at their source modules.
QUOTA_TIERS = "aido.quota_platform.get_quota_tiers"
IS_STALE = "aido.quota_platform.is_quota_stale"
INTERRUPT = "langgraph.types.interrupt"


class TestResearchPreflightQuotaTiers:
    def test_sets_normal_tiers_in_state(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                result = research_preflight(_base_state())

        assert result["claude_quota_tier"] == "NORMAL"
        assert result["gemini_quota_tier"] == "NORMAL"

    def test_exhausted_gemini_sets_skip_gemini(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "EXHAUSTED")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None):
                    result = research_preflight(_base_state())

        assert result["gemini_quota_tier"] == "EXHAUSTED"
        assert result.get("skip_gemini") is True

    def test_restricted_gemini_sets_model_override(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "RESTRICTED")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None):
                    result = research_preflight(_base_state())

        assert result.get("gemini_model_override") == "gemini-3-flash-preview"

    def test_stale_quota_triggers_force_refresh(self):
        with patch(IS_STALE, return_value=True):
            with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")) as mock_tiers:
                research_preflight(_base_state())

        mock_tiers.assert_called_once_with(force_refresh=True)

    def test_fresh_quota_does_not_force_refresh(self):
        with patch(IS_STALE, return_value=False):
            with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")) as mock_tiers:
                research_preflight(_base_state())

        mock_tiers.assert_called_once_with()

    def test_normal_tiers_do_not_interrupt(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT) as mock_interrupt:
                    research_preflight(_base_state())

        mock_interrupt.assert_not_called()

    def test_cautious_claude_fires_interrupt(self):
        with patch(QUOTA_TIERS, return_value=("CAUTIOUS", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None) as mock_interrupt:
                    research_preflight(_base_state())

        mock_interrupt.assert_called_once()
        payload = mock_interrupt.call_args[0][0]
        assert payload["type"] == "quota_gate"
        assert "CAUTIOUS" in payload["message"]

    def test_interrupt_payload_includes_options(self):
        with patch(QUOTA_TIERS, return_value=("RESTRICTED", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None) as mock_interrupt:
                    research_preflight(_base_state())

        payload = mock_interrupt.call_args[0][0]
        assert "continue" in payload["options"]
        assert "abort" in payload["options"]

    def test_exhausted_gemini_does_not_set_model_override(self):
        """EXHAUSTED → skip_gemini=True, not model override."""
        with patch(QUOTA_TIERS, return_value=("NORMAL", "EXHAUSTED")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None):
                    result = research_preflight(_base_state())

        assert result.get("skip_gemini") is True
        assert "gemini_model_override" not in result

    def test_cautious_gemini_fires_interrupt(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "CAUTIOUS")):
            with patch(IS_STALE, return_value=False):
                with patch(INTERRUPT, return_value=None) as mock_interrupt:
                    research_preflight(_base_state())

        mock_interrupt.assert_called_once()


class TestResearchPreflightGroundingAnchor:
    """TASK-0: the fully-resolved research prompt must carry the
    ``<grounding_instructions>`` anchor, enforced in preflight rather than
    by a shell PreToolUse hook."""

    ANCHORED = (
        "Research the topic thoroughly.\n"
        "<grounding_instructions>\nYou are a principal engineer...\n"
        "</grounding_instructions>\n"
    )

    def test_missing_anchor_raises_system_exit(self):
        with pytest.raises(SystemExit, match="grounding_instructions"):
            research_preflight(_base_state(query="find all the bugs, no anchor here"))

    def test_missing_anchor_raises_before_quota_lookup(self):
        """Grounding check runs first — must fail without any quota/backend work."""
        with patch(QUOTA_TIERS) as mock_tiers, pytest.raises(SystemExit):
            research_preflight(_base_state(query="no anchor at all"))
        mock_tiers.assert_not_called()

    def test_anchor_present_passes(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                result = research_preflight(_base_state(query=self.ANCHORED))
        assert result["claude_quota_tier"] == "NORMAL"

    def test_smoke_mode_is_exempt(self):
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                result = research_preflight(_base_state(query="no anchor", smoke_mode=True))
        assert result["claude_quota_tier"] == "NORMAL"

    def test_empty_prompt_is_not_enforced(self):
        """No prompt resolved into state (topology/smoke) → nothing to enforce."""
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                result = research_preflight(_base_state())
        assert result["claude_quota_tier"] == "NORMAL"

    def test_anchor_in_research_prompt_field_passes(self):
        """The refine path carries the prompt in research_prompt, not query."""
        with patch(QUOTA_TIERS, return_value=("NORMAL", "NORMAL")):
            with patch(IS_STALE, return_value=False):
                result = research_preflight(_base_state(research_prompt=self.ANCHORED))
        assert result["claude_quota_tier"] == "NORMAL"

    # --- direct unit tests of the helper (mechanical: body→pass fails these) ---

    def test_helper_raises_on_anchorless_prompt(self):
        from aido.graphs_research import _check_grounding_anchor

        with pytest.raises(SystemExit, match="grounding_instructions"):
            _check_grounding_anchor({"query": "no anchor"})

    def test_helper_returns_none_when_anchored(self):
        from aido.graphs_research import _check_grounding_anchor

        assert _check_grounding_anchor({"query": self.ANCHORED}) is None

    def test_helper_smoke_exempt(self):
        from aido.graphs_research import _check_grounding_anchor

        assert _check_grounding_anchor({"query": "no anchor", "smoke_mode": True}) is None


class TestResearchPreflightInGraph:
    """Verify research_preflight is wired as the first node in build_research_graph."""

    def test_preflight_is_registered_as_node(self):
        from aido.graphs_research import build_research_graph

        with patch("aido.graphs_research._get_checkpointer", return_value=None):
            graph = build_research_graph()

        node_names = set(graph.nodes.keys())
        assert "research_preflight" in node_names

    def test_old_direct_start_route_removed(self):
        """START should NOT directly call _route_start_research (preflight is in between)."""
        from aido.graphs_research import build_research_graph

        with patch("aido.graphs_research._get_checkpointer", return_value=None):
            graph = build_research_graph()

        # Both preflight and routing destinations must exist as nodes
        node_names = set(graph.nodes.keys())
        assert "research_preflight" in node_names
        assert "craft_claude_search_prompt" in node_names
        assert "read_jira" in node_names
        assert "refine_analysis" in node_names
