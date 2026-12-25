"""Tests for Research Graph v2 enhancements (E1–E5, D7, D9–D10).

Covers:
  - E1: _summarize_to_scratchpad — structured JSON output, fallback on failure
  - E2: adversarial critic — challenge_count extraction from structured JSON
  - E3: _check_sprt_stop — stopping condition on synthetic challenge histories
  - E4: _route_retrieval_tool — keyword/direct_read dispatch
  - E5: _moa_weights — temperature-scaled softmax math
  - D7: claude_researcher_enabled=False early exit
  - D9/D10: new config fields load from YAML; extensions default-on correctly
  - ResearchState new fields present and typed correctly
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch

from aido.cli_backends import CLIResponse
from aido.research_config import (
    BudgetConfig,
    ExtensionsConfig,
    ResearchConfig,
    RetrievalToolsConfig,
    SPRTConfig,
    load_research_config,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ok(content: str = "test output", model: str = "haiku") -> CLIResponse:
    return CLIResponse(
        content=content,
        model=model,
        backend="claude-code",
        success=True,
        usage={"input_tokens": 10, "output_tokens": 5},
        duration_ms=100,
    )


def _fail(error: str = "test error") -> CLIResponse:
    return CLIResponse(content="", model="haiku", backend="claude-code", success=False, error=error)


# ---------------------------------------------------------------------------
# E3: _check_sprt_stop
# ---------------------------------------------------------------------------


class TestCheckSprtStop:
    """Pure Python SPRT early stopping logic. No mocks needed."""

    def setup_method(self):
        from aido.nodes.research import _check_sprt_stop

        self._fn = _check_sprt_stop

    def test_empty_history_never_fires(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        assert self._fn([], cfg) is False

    def test_single_entry_never_fires_with_consecutive_2(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        assert self._fn([1], cfg) is False

    def test_fires_when_below_threshold_for_consecutive_rounds(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        # Last two rounds both at 1, which is <= 2 threshold
        assert self._fn([8, 4, 1, 1], cfg) is True

    def test_does_not_fire_when_last_round_above_threshold(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        # Last round has 3 challenges, above threshold of 2
        assert self._fn([8, 1, 3], cfg) is False

    def test_requires_consecutive_rounds_both_below(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        # First low, then high, then low — not consecutive
        assert self._fn([1, 5, 1], cfg) is False

    def test_threshold_is_inclusive(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        # Exactly at threshold (2 <= 2) for 2 rounds — should fire
        assert self._fn([9, 2, 2], cfg) is True

    def test_consecutive_3_requires_three_low_rounds(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=3)
        assert self._fn([8, 1, 1], cfg) is False  # only 2 low rounds
        assert self._fn([8, 1, 1, 1], cfg) is True  # 3 low rounds

    def test_min_rounds_prevents_early_fire(self):
        cfg = SPRTConfig(enabled=True, min_rounds=3, min_new_findings=2, consecutive_rounds=2)
        # History has 2 entries (both low), but min_rounds=3 means we need >= 3 entries
        assert self._fn([0, 0], cfg) is False

    def test_zero_challenge_count_fires_immediately(self):
        cfg = SPRTConfig(enabled=True, min_rounds=1, min_new_findings=2, consecutive_rounds=2)
        assert self._fn([9, 0, 0], cfg) is True


# ---------------------------------------------------------------------------
# E5: _moa_weights
# ---------------------------------------------------------------------------


class TestMoaWeights:
    """Temperature-scaled softmax weight computation. Pure math."""

    def setup_method(self):
        from aido.nodes.research import _moa_weights

        self._fn = _moa_weights

    def test_equal_confidence_gives_equal_weights(self):
        w_a, w_b = self._fn(0.5, 0.5)
        assert abs(w_a - 0.5) < 1e-9
        assert abs(w_b - 0.5) < 1e-9

    def test_weights_sum_to_one(self):
        for conf_a, conf_b in [(0.9, 0.3), (0.1, 0.9), (0.7, 0.7), (0.0, 1.0)]:
            w_a, w_b = self._fn(conf_a, conf_b)
            assert abs(w_a + w_b - 1.0) < 1e-9

    def test_higher_confidence_gets_higher_weight(self):
        w_a, w_b = self._fn(0.9, 0.3)
        assert w_a > w_b

    def test_weights_are_positive(self):
        w_a, w_b = self._fn(0.1, 0.9)
        assert w_a > 0
        assert w_b > 0

    def test_tau_affects_sharpness(self):
        # Lower tau → sharper separation
        w_sharp_a, _ = self._fn(0.9, 0.1, tau=0.1)
        w_flat_a, _ = self._fn(0.9, 0.1, tau=10.0)
        assert w_sharp_a > w_flat_a  # sharper tau pushes high-conf higher

    def test_zero_confidence_does_not_crash(self):
        w_a, w_b = self._fn(0.0, 0.0)
        assert abs(w_a + w_b - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# E1: _summarize_to_scratchpad
# ---------------------------------------------------------------------------


class TestSummarizeToScratchpad:
    """Scratchpad summarization — verify structured output parsing and fallback."""

    def _cfg(self):
        return ResearchConfig(scratchpad_model=["haiku"])

    def test_returns_structured_entry_on_valid_json(self):
        from aido.nodes.research import _summarize_to_scratchpad

        valid_json = json.dumps(
            {
                "key_findings": ["Finding A", "Finding B"],
                "open_gaps": ["Gap 1"],
                "source_references": ["https://example.com"],
                "confidence": 0.82,
            }
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok(valid_json)):
            entry = _summarize_to_scratchpad("some findings text", self._cfg())

        assert entry["key_findings"] == ["Finding A", "Finding B"]
        assert entry["open_gaps"] == ["Gap 1"]
        assert entry["source_references"] == ["https://example.com"]
        assert abs(entry["confidence"] - 0.82) < 1e-6

    def test_strips_markdown_code_fences(self):
        from aido.nodes.research import _summarize_to_scratchpad

        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "key_findings": ["X"],
                    "open_gaps": [],
                    "source_references": [],
                    "confidence": 0.6,
                }
            )
            + "\n```"
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok(fenced)):
            entry = _summarize_to_scratchpad("findings", self._cfg())

        assert entry["key_findings"] == ["X"]
        assert abs(entry["confidence"] - 0.6) < 1e-6

    def test_clamps_confidence_to_0_1(self):
        from aido.nodes.research import _summarize_to_scratchpad

        out_of_range = json.dumps(
            {
                "key_findings": [],
                "open_gaps": [],
                "source_references": [],
                "confidence": 1.5,
            }
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok(out_of_range)):
            entry = _summarize_to_scratchpad("findings", self._cfg())

        assert entry["confidence"] == 1.0

    def test_falls_back_on_api_failure(self):
        from aido.nodes.research import _summarize_to_scratchpad

        with patch("aido.nodes.research._retry_claude_call", return_value=_fail()):
            entry = _summarize_to_scratchpad("some findings", self._cfg())

        # Fallback provides a minimal valid structure
        assert isinstance(entry, dict)
        assert "key_findings" in entry
        assert "open_gaps" in entry
        assert "confidence" in entry
        # Confidence is low (degraded fallback)
        assert entry["confidence"] < 0.5

    def test_falls_back_on_invalid_json(self):
        from aido.nodes.research import _summarize_to_scratchpad

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok("not valid json {")):
            entry = _summarize_to_scratchpad("findings with https://source.com", self._cfg())

        assert isinstance(entry, dict)
        assert "confidence" in entry
        # URLs in findings should be extracted into source_references fallback
        assert "https://source.com" in entry.get("source_references", [])

    def test_empty_findings_returns_zero_confidence(self):
        from aido.nodes.research import _summarize_to_scratchpad

        entry = _summarize_to_scratchpad("", self._cfg())
        assert entry["confidence"] == 0.0
        assert entry["key_findings"] == []


# ---------------------------------------------------------------------------
# E2: adversarial critic — challenge_count parsing
# ---------------------------------------------------------------------------


class TestAdversarialCriticParsing:
    """challenge_count extraction from structured JSON output (E2)."""

    def _make_state(self, gap_content: str = "test gap analysis") -> dict:
        return {
            "gemini_gap_prompt": gap_content,
            "claude_gap_prompt": gap_content,
            "research_prompt": "test research query",
            "current_loop": 2,
            "research_config": ResearchConfig(
                adversarial_critic_model=["test-claude"],
                extensions=ExtensionsConfig(adversarial_critic=True),
            ).to_dict(),
        }

    def test_claude_critic_extracts_challenge_count_from_json(self):
        from aido.nodes.research import cross_review_claude_node

        critic_output = json.dumps(
            {
                "findings": [
                    {
                        "severity": "high",
                        "category": "unsupported-claim",
                        "description": "Missing citation",
                    },
                    {
                        "severity": "medium",
                        "category": "logical-gap",
                        "description": "Inconsistent logic",
                    },
                ],
                "challenge_count": 2,
            }
        )

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok(critic_output)):
            result = cross_review_claude_node(self._make_state())

        # sprt_challenge_history must contain the extracted challenge_count
        assert "sprt_challenge_history" in result
        assert result["sprt_challenge_history"] == [2]

    def test_gemini_critic_extracts_challenge_count_from_json(self):
        from aido.nodes.research import cross_review_gemini_node

        critic_output = json.dumps(
            {
                "findings": [
                    {
                        "severity": "low",
                        "category": "weak-assumption",
                        "description": "Needs more data",
                    },
                ],
                "challenge_count": 1,
            }
        )

        with patch("aido.research_config.invoke_with_fallback", return_value=_ok(critic_output)):
            result = cross_review_gemini_node(self._make_state())

        assert "sprt_challenge_history" in result
        assert result["sprt_challenge_history"] == [1]

    def test_challenge_count_zero_on_parse_failure(self):
        from aido.nodes.research import cross_review_claude_node

        with patch("aido.nodes.research._retry_claude_call", return_value=_ok("not json")):
            result = cross_review_claude_node(self._make_state())

        # Should still return sprt_challenge_history with 0 challenges
        assert result.get("sprt_challenge_history", [0])[0] == 0

    def test_empty_gap_prompt_returns_empty_review(self):
        from aido.nodes.research import cross_review_claude_node

        state = self._make_state(gap_content="")
        state["gemini_gap_prompt"] = ""
        result = cross_review_claude_node(state)
        assert result == {"claude_cross_review": ""}


# ---------------------------------------------------------------------------
# D7: claude_researcher_enabled
# ---------------------------------------------------------------------------


class TestClaudeResearcherEnabled:
    """D7: claude_researcher_enabled=False skips Claude researcher entirely."""

    def _make_state(self, enabled: bool) -> dict:
        return {
            "research_prompt": "test",
            "merged_search_prompt": "refined test",
            "current_loop": 1,
            "research_config": ResearchConfig(
                mode="dual",
                claude_researcher_enabled=enabled,
            ).to_dict(),
        }

    def test_disabled_returns_empty_findings_without_api_call(self):
        from aido.nodes.research import claude_researcher_node

        with patch("aido.nodes.research._retry_claude_call") as mock_call:
            result = claude_researcher_node(self._make_state(enabled=False))

        # No API calls when disabled
        mock_call.assert_not_called()
        assert result["claude_findings"] == ""
        assert result["run_stats"].get("claude_skipped") is True

    def test_enabled_proceeds_normally(self):
        from aido.nodes.research import claude_researcher_node

        # Only check it doesn't skip early — just mock the internals to succeed
        with patch("aido.nodes.research._retry_claude_call", return_value=_fail("stop")):
            result = claude_researcher_node(self._make_state(enabled=True))

        # Should have attempted the Claude call (even if it failed)
        assert "claude_findings" in result
        # Not skipped
        assert not result.get("run_stats", {}).get("claude_skipped")


# ---------------------------------------------------------------------------
# D9/D10: ResearchConfig — new fields load from YAML
# ---------------------------------------------------------------------------


class TestResearchConfigV2Fields:
    """New v2 config fields load correctly from YAML and defaults are right."""

    def test_default_sprt_config(self):
        cfg = ResearchConfig()
        assert cfg.sprt.enabled is True
        assert cfg.sprt.min_new_findings == 2
        assert cfg.sprt.consecutive_rounds == 2

    def test_default_extensions_config(self):
        cfg = ResearchConfig()
        assert cfg.extensions.scratchpad is True  # zero-cost, default-on
        assert cfg.extensions.iew_voting is True  # zero-cost, default-on
        assert cfg.extensions.sprt is True  # zero-cost, default-on
        assert cfg.extensions.adversarial_critic is False  # costs tokens, default-off

    def test_default_retrieval_tools_config(self):
        cfg = ResearchConfig()
        assert cfg.retrieval_tools.keyword is True
        assert cfg.retrieval_tools.direct_read is True
        assert cfg.retrieval_tools.semantic is False  # requires embedding infra

    def test_default_budget_config(self):
        cfg = ResearchConfig()
        assert cfg.budgets.claude_tokens == 0  # uncapped by default
        assert cfg.budgets.gemini_api_usd == 0.0  # uncapped by default

    def test_normal_yaml_loads_new_fields(self, preset_dir):
        cfg = load_research_config(os.path.join(preset_dir, "research_normal.yaml"))
        assert isinstance(cfg.sprt, SPRTConfig)
        assert isinstance(cfg.extensions, ExtensionsConfig)
        assert isinstance(cfg.retrieval_tools, RetrievalToolsConfig)
        assert isinstance(cfg.budgets, BudgetConfig)

    def test_deep_yaml_has_adversarial_critic_enabled(self, preset_dir):
        cfg = load_research_config(os.path.join(preset_dir, "research_deep.yaml"))
        assert cfg.extensions.adversarial_critic is True

    def test_normal_yaml_has_adversarial_critic_disabled(self, preset_dir):
        cfg = load_research_config(os.path.join(preset_dir, "research_normal.yaml"))
        assert cfg.extensions.adversarial_critic is False

    def test_deep_yaml_has_gemini_api_budget(self, preset_dir):
        cfg = load_research_config(os.path.join(preset_dir, "research_deep.yaml"))
        assert cfg.budgets.gemini_api_usd > 0.0

    def test_from_dict_roundtrip_preserves_v2_fields(self):
        original = ResearchConfig(
            sprt=SPRTConfig(min_new_findings=3, consecutive_rounds=4),
            extensions=ExtensionsConfig(adversarial_critic=True),
            budgets=BudgetConfig(claude_tokens=1000),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.sprt.min_new_findings == 3
        assert restored.sprt.consecutive_rounds == 4
        assert restored.extensions.adversarial_critic is True
        assert restored.budgets.claude_tokens == 1000


# ---------------------------------------------------------------------------
# ResearchState v2 fields
# ---------------------------------------------------------------------------


class TestResearchStateV2Fields:
    """New v2 state fields are present and use correct reducer annotations."""

    def test_new_fields_exist_on_type(self):
        from aido.state import ResearchState

        annotations = ResearchState.__annotations__
        assert "scratchpad" in annotations
        assert "sprt_challenge_history" in annotations
        assert "retrieval_tool_log" in annotations
        assert "iew_weights" in annotations
        assert "token_usage_log" in annotations

    def test_scratchpad_entry_typedict_fields(self):
        from aido.state import ScratchpadEntry

        fields = ScratchpadEntry.__annotations__
        assert "key_findings" in fields
        assert "open_gaps" in fields
        assert "source_references" in fields
        assert "confidence" in fields

    def test_retrieval_tool_call_typedict_fields(self):
        from aido.state import RetrievalToolCall

        fields = RetrievalToolCall.__annotations__
        assert "worker" in fields
        assert "round" in fields
        assert "tool" in fields
        assert "query" in fields
        assert "url" in fields

    def test_merge_lists_reducer_appends(self):
        from aido.state import _merge_lists

        left = [1, 2]
        right = [3, 4]
        merged = _merge_lists(left, right)
        assert merged == [1, 2, 3, 4]

    def test_merge_lists_handles_none(self):
        from aido.state import _merge_lists

        assert _merge_lists(None, [1, 2]) == [1, 2]
        assert _merge_lists([1, 2], None) == [1, 2]
        assert _merge_lists(None, None) == []


# ---------------------------------------------------------------------------
# E4: retrieval tool router
# ---------------------------------------------------------------------------


class TestRetrievalToolRouter:
    """E4: _route_retrieval_tool dispatches to the right backend."""

    def _cfg(self, keyword=True, direct_read=True, semantic=False):
        return ResearchConfig(
            retrieval_tools=RetrievalToolsConfig(
                keyword=keyword, direct_read=direct_read, semantic=semantic
            )
        )

    def test_keyword_returns_query_string(self):
        from aido.nodes.research import _route_retrieval_tool

        result = _route_retrieval_tool(
            {"tool": "keyword", "query": "LangGraph Supervisor"}, self._cfg()
        )
        assert result == "LangGraph Supervisor"

    def test_direct_read_fetches_url(self):
        # TASK-0: direct_read delegates to fetch_and_extract (web_fetch config present by default)
        from aido.nodes.research import _route_retrieval_tool

        with patch(
            "aido.research.web_fetch.fetch_and_extract", return_value="page content"
        ) as mock_fe:
            result = _route_retrieval_tool(
                {"tool": "direct_read", "query": "", "url": "https://example.com"},
                self._cfg(),
            )
        mock_fe.assert_called_once()
        assert result == "page content"

    def test_direct_read_disabled_falls_through_to_keyword(self):
        from aido.nodes.research import _route_retrieval_tool

        # When direct_read=False, even direct_read tool falls through
        result = _route_retrieval_tool(
            {"tool": "direct_read", "query": "fallback query", "url": "https://example.com"},
            self._cfg(direct_read=False),
        )
        # Should return the query (keyword fallback) not the URL content
        assert result == "fallback query"

    def test_semantic_disabled_falls_back_to_keyword(self):
        from aido.nodes.research import _route_retrieval_tool

        # semantic=False in config → not enabled, falls through to keyword (returns query)
        result = _route_retrieval_tool(
            {"tool": "semantic", "query": "vector search query"}, self._cfg(semantic=False)
        )
        assert result == "vector search query"

    def test_semantic_enabled_but_not_implemented_returns_message(self):
        from aido.nodes.research import _route_retrieval_tool

        # semantic=True in config → enabled but infra deferred → returns informational message
        result = _route_retrieval_tool(
            {"tool": "semantic", "query": "vector search query"}, self._cfg(semantic=True)
        )
        assert "not yet available" in result
        assert "vector search query" in result

    def test_unknown_tool_defaults_to_keyword(self):
        from aido.nodes.research import _route_retrieval_tool

        result = _route_retrieval_tool({"tool": "unknown_tool", "query": "my query"}, self._cfg())
        assert result == "my query"
