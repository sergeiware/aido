"""Tests for research v2 node functions.

Covers:
  - _extract_urls, _split_sections, _validate_citations (P1.1 helpers)
  - _cap_report_for_synthesis (P1.1 core logic)
  - craft_claude_search_prompt_node (P1.4)
  - gap_analysis_node (P2.1)
  - _check_convergence (P2.3)
  - merge_findings_node (integrated)
"""

from unittest.mock import patch

import pytest

from aido.cli_backends import CLIResponse


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch):
    """Clear real API keys so make_backend() uses CLIBridgeBackend (tests mock invoke_with_fallback)."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)


# --- Helpers ---


def _ok(
    content="Detailed test response with sufficient content for validation.",
    model="test-model",
    backend="claude-code",
):
    return CLIResponse(
        content=content,
        model=model,
        backend=backend,
        success=True,
        usage={"input_tokens": 100, "output_tokens": 50},
        duration_ms=1000,
    )


def _fail(error="test error"):
    return CLIResponse(content="", model="test-model", backend="test", success=False, error=error)


# ---------------------------------------------------------------------------
# P1.1: Citation helper tests
# ---------------------------------------------------------------------------


class TestExtractUrls:
    def test_extracts_http_urls(self):
        from aido.nodes.research import _extract_urls

        text = "See https://example.com/foo and http://bar.org/baz for details."
        urls = _extract_urls(text)
        assert "https://example.com/foo" in urls
        assert "http://bar.org/baz" in urls

    def test_empty_string(self):
        from aido.nodes.research import _extract_urls

        assert _extract_urls("") == []

    def test_no_urls(self):
        from aido.nodes.research import _extract_urls

        assert _extract_urls("just plain text") == []

    def test_urls_in_markdown_links(self):
        from aido.nodes.research import _extract_urls

        text = "[Source](https://example.com/doc)"
        urls = _extract_urls(text)
        assert len(urls) == 1
        assert "https://example.com/doc" in urls[0]


class TestSplitSections:
    def test_splits_by_h2_headers(self):
        from aido.nodes.research import _split_sections

        text = "intro\n## Section 1\nbody1\n## Section 2\nbody2"
        sections = _split_sections(text)
        assert len(sections) == 3  # intro + 2 sections
        assert sections[0][0] == ""  # intro has no heading
        assert sections[1][0] == "## Section 1"
        assert "body1" in sections[1][1]
        assert sections[2][0] == "## Section 2"

    def test_single_section_no_headers(self):
        from aido.nodes.research import _split_sections

        text = "just some text without headers"
        sections = _split_sections(text)
        assert len(sections) == 1
        assert sections[0][0] == ""

    def test_empty_string(self):
        from aido.nodes.research import _split_sections

        sections = _split_sections("")
        assert len(sections) == 1

    def test_h3_not_split(self):
        from aido.nodes.research import _split_sections

        text = "## Main\nbody\n### Sub\nsub body"
        sections = _split_sections(text)
        assert len(sections) == 1
        assert "### Sub" in sections[0][1]


class TestValidateCitations:
    def test_finds_missing_urls(self):
        from aido.nodes.research import _validate_citations

        original = [
            ("## Section 1", "Claim from https://example.com/a"),
            ("## Section 2", "Claim from https://example.com/b"),
        ]
        summary = "Summary mentioning https://example.com/a only"
        result = _validate_citations(original, summary)
        assert "https://example.com/b" in result
        assert "Additional Sources" in result

    def test_all_urls_present(self):
        from aido.nodes.research import _validate_citations

        original = [("## S1", "https://example.com/a")]
        summary = "https://example.com/a"
        result = _validate_citations(original, summary)
        assert result == ""

    def test_no_urls_in_original(self):
        from aido.nodes.research import _validate_citations

        original = [("## S1", "plain text")]
        summary = "summary"
        result = _validate_citations(original, summary)
        assert result == ""


# ---------------------------------------------------------------------------
# P1.1: _cap_report_for_synthesis
# ---------------------------------------------------------------------------


class TestCapReportForSynthesis:
    def test_returns_unchanged_when_under_cap(self):
        from aido.nodes.research import _cap_report_for_synthesis
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        report = "## Section\nShort report"
        result = _cap_report_for_synthesis(report, 50000, cfg)
        assert result == report

    def test_returns_unchanged_when_cap_is_zero(self):
        from aido.nodes.research import _cap_report_for_synthesis
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        report = "x" * 100000
        result = _cap_report_for_synthesis(report, 0, cfg)
        assert result == report

    def test_returns_unchanged_for_single_section(self):
        from aido.nodes.research import _cap_report_for_synthesis
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        report = "No headers, just a very long text " * 5000
        result = _cap_report_for_synthesis(report, 1000, cfg)
        assert result == report  # Can't split single section

    @patch("aido.nodes.research._retry_claude_call")
    def test_summarizes_older_sections_when_over_cap(self, mock_retry):
        from aido.nodes.research import _cap_report_for_synthesis
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        mock_retry.return_value = _ok(
            "## Summary\nCondensed old content with https://old.com/source"
        )
        report = (
            "## Old Section 1\n" + "old content https://old.com/source " * 500 + "\n"
            "## Old Section 2\n" + "more old content " * 500 + "\n"
            "## Old Section 3\n" + "even more old " * 500 + "\n"
            "## Recent Section 4\n" + "recent content " * 500 + "\n"
            "## Recent Section 5\n" + "newest content " * 500
        )
        result = _cap_report_for_synthesis(report, 1000, cfg)
        assert "Prior Research Summary" in result
        assert mock_retry.called

    @patch("aido.nodes.research._retry_claude_call")
    def test_fallback_on_summarization_failure(self, mock_retry):
        from aido.nodes.research import _cap_report_for_synthesis
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        mock_retry.return_value = _fail("timeout")
        report = (
            "## Old 1\n" + "old " * 500 + "\n"
            "## Old 2\n" + "old " * 500 + "\n"
            "## Old 3\n" + "old " * 500 + "\n"
            "## Recent 4\n" + "new " * 500 + "\n"
            "## Recent 5\n" + "newest " * 500
        )
        result = _cap_report_for_synthesis(report, 1000, cfg)
        assert "Prior Research Summary" in result


# ---------------------------------------------------------------------------
# P1.4: craft_claude_search_prompt_node
# ---------------------------------------------------------------------------


class TestCraftPromptBriefV2Node:
    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_search_prompt(self, mock_retry, test_research_state):
        from aido.nodes.research import craft_claude_search_prompt_node

        mock_retry.return_value = _ok("## Refined Query\nFocused research on testing patterns...")
        result = craft_claude_search_prompt_node(test_research_state)
        assert "merged_search_prompt" in result
        assert len(result["merged_search_prompt"]) > 0

    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_empty_on_failure(self, mock_retry, test_research_state):
        from aido.nodes.research import craft_claude_search_prompt_node

        mock_retry.return_value = _fail("timeout")
        result = craft_claude_search_prompt_node(test_research_state)
        assert result == {}

    def test_skips_when_craft_prompt_none(self, test_research_state):
        from aido.nodes.research import craft_claude_search_prompt_node

        config = dict(test_research_state["research_config"])
        config["prompt_style"] = {
            "craft_prompt": "none",
            "detail_level": "standard",
            "source_format": "structured",
            "search_breadth": "balanced",
            "citation_mode": "standard",
        }
        state = {**test_research_state, "research_config": config}
        result = craft_claude_search_prompt_node(state)
        assert result == {}

    def test_returns_empty_when_no_query(self, test_research_state):
        from aido.nodes.research import craft_claude_search_prompt_node

        state = {**test_research_state, "research_prompt": ""}
        result = craft_claude_search_prompt_node(state)
        assert result == {}


# ---------------------------------------------------------------------------
# P2.1: gap_analysis_node
# ---------------------------------------------------------------------------


class TestGapAnalysisV2Node:
    @patch("aido.nodes.research._retry_claude_call")
    def test_produces_merged_search_prompt(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        mock_retry.return_value = _ok(
            "## Gap Analysis\n- Missing coverage of X\n\n## Refined Query\nResearch X in depth"
        )
        state = {**test_research_state, "merged_report": "Existing report about testing"}
        result = gap_analysis_node(state)
        assert "merged_search_prompt" in result
        assert "Research X" in result["merged_search_prompt"]
        assert "gap_analysis" not in result  # not a ResearchState field

    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_empty_when_no_synthesis(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        state = {**test_research_state, "merged_report": ""}
        result = gap_analysis_node(state)
        assert result == {}

    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_empty_on_failure(self, mock_retry, test_research_state):
        from aido.nodes.research import gap_analysis_node

        mock_retry.return_value = _fail("timeout")
        state = {**test_research_state, "merged_report": "Some synthesis content here"}
        result = gap_analysis_node(state)
        assert result == {}

    @patch("aido.nodes.research._retry_claude_call")
    def test_uses_full_content_as_merged_search_prompt_when_no_header(
        self, mock_retry, test_research_state
    ):
        from aido.nodes.research import gap_analysis_node

        mock_retry.return_value = _ok("General analysis without structured headers covering gaps")
        state = {**test_research_state, "merged_report": "Report content"}
        result = gap_analysis_node(state)
        assert "General analysis" in result["merged_search_prompt"]


# ---------------------------------------------------------------------------
# P2.3: Convergence detection
# ---------------------------------------------------------------------------


class TestCheckConvergence:
    def test_below_threshold_returns_true(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(10000, 10200) is True  # 2% growth

    def test_above_threshold_returns_false(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(10000, 11000) is False  # 10% growth

    def test_exact_threshold_returns_false(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(10000, 10500) is False  # 5% = not converged

    def test_shrink_returns_true(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(10000, 9900) is True  # -1% = converged

    def test_zero_prev_returns_false(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(0, 1000) is False

    def test_custom_threshold(self):
        from aido.nodes.research import _check_convergence

        assert _check_convergence(10000, 10800, threshold=0.1) is True  # 8% < 10%
        assert _check_convergence(10000, 11500, threshold=0.1) is False  # 15% > 10%


# ---------------------------------------------------------------------------
# Synthesis v2 node
# ---------------------------------------------------------------------------


class TestSynthesisV2Node:
    @patch("aido.nodes.research._retry_claude_call")
    def test_basic_synthesis_returns_content(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _ok(
            "# Research Report\n\n## Findings\nDetailed synthesis of research findings..."
        )
        state = {
            **test_research_state,
            "claude_findings": "Claude found X about testing",
            "gemini_findings": "Gemini found Y about testing",
        }
        config = dict(state["research_config"])
        config["mode"] = "dual"
        state["research_config"] = config
        result = merge_findings_node(state)
        assert "merged_report" in result
        assert "report_content" in result
        assert "current_loop" in result

    @patch("aido.nodes.research._retry_claude_call")
    def test_regression_guard_blocks_shrink(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        big_report = "# Big Report\n" + "content " * 2000
        mock_retry.return_value = _ok("tiny")  # Much smaller than existing
        state = {
            **test_research_state,
            "claude_findings": "New findings",
            "gemini_findings": "More findings",
            "report_content": big_report,
        }
        config = dict(state["research_config"])
        config["mode"] = "dual"
        state["research_config"] = config
        result = merge_findings_node(state)
        # Should keep the old report, not the tiny new one
        assert result["report_content"] == big_report

    @patch("aido.nodes.research._retry_claude_call")
    def test_dual_mode_aborts_when_claude_fails(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        state = {
            **test_research_state,
            "claude_findings": "",
            "gemini_findings": "Gemini output",
        }
        config = dict(state["research_config"])
        config["mode"] = "dual"
        state["research_config"] = config
        result = merge_findings_node(state)
        assert "aborted" in result["merged_report"].lower()
        assert not mock_retry.called

    @patch("aido.nodes.research._retry_claude_call")
    def test_convergence_flag_set(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        prev_report = "# Report\n" + "x" * 10000
        new_report = prev_report + "tiny addition"
        mock_retry.return_value = _ok(new_report)
        state = {
            **test_research_state,
            "claude_findings": "New findings",
            "gemini_findings": "More findings",
            "report_content": prev_report,
        }
        config = dict(state["research_config"])
        config["mode"] = "dual"
        state["research_config"] = config
        result = merge_findings_node(state)
        assert result.get("run_stats", {}).get("converged") is True

    @patch("aido.nodes.research._retry_claude_call")
    def test_error_on_synthesis_failure(self, mock_retry, test_research_state):
        from aido.nodes.research import merge_findings_node

        mock_retry.return_value = _fail("timeout")
        state = {
            **test_research_state,
            "claude_findings": "Findings here",
        }
        # Use solo mode so dual guard doesn't fire
        config = dict(state["research_config"])
        config["mode"] = "solo"
        state["research_config"] = config
        result = merge_findings_node(state)
        assert "error" in result["merged_report"].lower()


# ---------------------------------------------------------------------------
# Graph structure tests
# ---------------------------------------------------------------------------


class TestResearchGraphCompilation:
    def test_compiles(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        assert graph is not None

    def test_has_expected_nodes(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        expected = {
            "craft_claude_search_prompt",
            "researcher",
            "critic_node",
            "deliberation_node",
            "round_synthesis_node",
            "convergence_node",
            "commit_report",
        }
        assert expected.issubset(node_names)


class TestStepWrapV2:
    def test_pre_pause_fires_before_node(self):
        from aido.graphs_research import _step_wrap

        calls = []

        def fake_node(state):
            calls.append("node_executed")
            return {"result": "ok"}

        wrapped = _step_wrap(fake_node, "test_node")

        # Without test mode, node runs normally
        result = wrapped({"test_mode": False})
        assert result == {"result": "ok"}
        assert calls == ["node_executed"]

    def test_preserves_function_name(self):
        from aido.graphs_research import _step_wrap

        def my_node(state):
            return {}

        wrapped = _step_wrap(my_node, "test")
        assert wrapped.__name__ == "my_node"


# ---------------------------------------------------------------------------
# Config propagation tests — verify nodes read config values, not hardcoded defaults
# ---------------------------------------------------------------------------


class TestConfigPropagation:
    """Verify that node functions use config values from state, not hardcoded defaults."""

    def _make_state(self, test_config, tmp_path, **overrides):
        """Build a minimal state dict with a real config."""
        cfg_dict = test_config.to_dict()
        for k, v in overrides.pop("config_overrides", {}).items():
            # Support dotted keys like "synthesis.convergence_threshold"
            parts = k.split(".")
            d = cfg_dict
            for p in parts[:-1]:
                d = d.setdefault(p, {})
            d[parts[-1]] = v
        report_path = str(tmp_path / "test_report.md")
        state = {
            "research_prompt": "config propagation test",
            "jira_key": "",
            "jira_description": "",
            "epic_description": "",
            "jira_success": False,
            "claude_findings": "Claude findings for config test " + "x" * 500,
            "gemini_findings": "",
            "merged_report": "",
            "report_content": "",
            "report_path": report_path,
            "claude_search_prompt": "",
            "max_loops": 1,
            "current_loop": 1,
            "merged_search_prompt": "",
            "loop_history": "",
            "research_config": cfg_dict,
            "depth": "deep",
            "run_stats": {},
            "run_start_time": 0,
            "total_timeout_s": 0,
            "converged": False,
            "test_mode": False,
            "messages": [],
        }
        state.update(overrides)
        return state

    @patch("aido.nodes.research._retry_claude_call")
    def test_convergence_threshold_from_config(self, mock_call, test_config, tmp_path):
        """Synthesis node uses convergence_threshold from config, not hardcoded 0.05."""
        from aido.nodes.research import merge_findings_node

        # Set a very high threshold (50%) so that any growth triggers convergence
        # Use solo mode — we're only providing claude_research
        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={
                "synthesis.convergence_threshold": 0.50,
                "mode": "solo",
            },
            report_content="x" * 1000,
            current_loop=2,
        )

        # Synthesis returns slightly larger report (10% growth, below 50% threshold)
        mock_call.return_value = _ok("y" * 1100)
        result = merge_findings_node(state)
        # 10% growth < 50% threshold → should converge
        assert result.get("converged") is True

    @patch("aido.nodes.research._retry_claude_call")
    def test_convergence_threshold_default_does_not_trigger(self, mock_call, test_config, tmp_path):
        """With default 5% threshold, 10% growth should NOT converge."""
        from aido.nodes.research import merge_findings_node

        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={"mode": "solo"},
            report_content="x" * 1000,
            current_loop=2,
        )

        # 10% growth > 5% default threshold → should not converge
        mock_call.return_value = _ok("y" * 1100)
        result = merge_findings_node(state)
        assert result.get("converged") is False

    @patch("aido.nodes.research._retry_claude_call")
    def test_size_regression_threshold_from_config(self, mock_call, test_config, tmp_path):
        """Synthesis uses size_regression_threshold from config, not hardcoded 0.5."""
        from aido.nodes.research import merge_findings_node

        # Set high threshold (0.90) — reject if new < 90% of old
        # Use solo mode — we're only providing claude_research
        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={
                "synthesis.size_regression_threshold": 0.90,
                "mode": "solo",
            },
            report_content="x" * 1000,
            current_loop=2,
        )

        # Return 80% of original → should be blocked (80% < 90% threshold)
        mock_call.return_value = _ok("y" * 800)
        result = merge_findings_node(state)
        # Blocked: synthesis should be the original content, not the new content
        assert result["merged_report"] == "x" * 1000

    @patch("aido.nodes.research._retry_claude_call")
    def test_gap_analysis_input_cap_from_config(self, mock_call, test_config, tmp_path):
        """Gap analysis truncates synthesis to gap_analysis_input_cap from config."""
        from aido.nodes.research import gap_analysis_node

        # Set a small cap so we can verify truncation happens
        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={"synthesis.gap_analysis_input_cap": 100},
            merged_report="z" * 500,
            current_loop=1,
        )

        mock_call.return_value = _ok("Refined query from gap analysis")
        gap_analysis_node(state)

        # Verify the prompt passed to _retry_claude_call contains truncated synthesis
        call_args = mock_call.call_args
        prompt = call_args[0][1]  # Second positional arg is the prompt
        # The full 500-char synthesis should NOT appear in the prompt
        assert "z" * 500 not in prompt
        # But at least 100 z's should appear (the cap)
        assert "z" * 100 in prompt

    @patch("aido.nodes.research._retry_claude_call")
    def test_craft_prompt_model_from_config(self, mock_call, test_config, tmp_path):
        """craft_prompt node passes model from config to _retry_claude_call."""
        from aido.nodes.research import craft_claude_search_prompt_node

        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={"prompt_style.craft_prompt_model": ["custom-craft-model"]},
        )

        mock_call.return_value = _ok("Crafted research prompt")
        craft_claude_search_prompt_node(state)

        call_args = mock_call.call_args
        models = call_args[0][0]  # First positional arg is model list
        assert models == ["custom-craft-model"]

    @patch("aido.nodes.research._retry_claude_call")
    def test_synthesis_model_from_config(self, mock_call, test_config, tmp_path):
        """Synthesis node passes model from config to _retry_claude_call."""
        from aido.nodes.research import merge_findings_node

        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={
                "synthesis.model": ["custom-synthesis-model"],
                "mode": "solo",
            },
        )

        mock_call.return_value = _ok("Synthesized report content " + "w" * 500)
        merge_findings_node(state)

        call_args = mock_call.call_args
        models = call_args[0][0]
        assert models == ["custom-synthesis-model"]

    @patch("aido.nodes.research._retry_claude_call")
    def test_craft_prompt_effort_from_config(self, mock_call, test_config, tmp_path):
        """craft_prompt node passes effort from claude_thinking config."""
        from aido.nodes.research import craft_claude_search_prompt_node

        state = self._make_state(
            test_config, tmp_path, config_overrides={"claude_thinking.craft_prompt": "low"}
        )

        mock_call.return_value = _ok("Crafted research prompt")
        craft_claude_search_prompt_node(state)

        call_kwargs = mock_call.call_args[1]
        assert call_kwargs.get("effort") == "low"

    @patch("aido.nodes.research._retry_claude_call")
    def test_synthesis_effort_from_config(self, mock_call, test_config, tmp_path):
        """Synthesis node passes effort from claude_thinking config."""
        from aido.nodes.research import merge_findings_node

        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={
                "claude_thinking.synthesis": "high",
                "mode": "solo",
            },
        )

        mock_call.return_value = _ok("Synthesized report content " + "w" * 500)
        merge_findings_node(state)

        call_kwargs = mock_call.call_args[1]
        assert call_kwargs.get("effort") == "high"

    @patch("aido.nodes.research._retry_claude_call")
    def test_gap_analysis_effort_from_config(self, mock_call, test_config, tmp_path):
        """Gap analysis node passes effort from claude_thinking config."""
        from aido.nodes.research import gap_analysis_node

        state = self._make_state(
            test_config,
            tmp_path,
            config_overrides={"claude_thinking.gap_analysis": "medium"},
            merged_report="z" * 500,
            current_loop=1,
        )

        mock_call.return_value = _ok("Refined query from gap analysis")
        gap_analysis_node(state)

        call_kwargs = mock_call.call_args[1]
        assert call_kwargs.get("effort") == "medium"


# ---------------------------------------------------------------------------
# refine_analysis_node (--refine mode entry point)
# ---------------------------------------------------------------------------


def _make_state(**overrides):
    """Build a minimal ResearchState dict for standalone node tests."""
    base = {
        "research_prompt": "test prompt",
        "jira_key": "",
        "jira_description": "",
        "epic_description": "",
        "jira_success": False,
        "claude_findings": "",
        "gemini_findings": "",
        "merged_report": "",
        "report_content": "",
        "report_path": "/tmp/test_report.md",
        "merged_search_prompt": "",
        "claude_search_prompt": "",
        "gemini_search_prompt": "",
        "current_loop": 1,
        "converged": False,
        "research_config": {},
    }
    base.update(overrides)
    return base


class TestRefineAnalysisNode:
    """Tests for refine_analysis_node — the --refine mode entry point."""

    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_refined_query_with_steering(self, mock_claude):
        from aido.nodes.research import refine_analysis_node

        mock_claude.return_value = _ok("Refined query: investigate CRDTs for frontmatter sync")
        state = _make_state(
            research_prompt="Focus on conflict resolution patterns",
            report_content="# Existing Report\n\nSome content about sync engines.",
        )

        result = refine_analysis_node(state)

        assert "merged_search_prompt" in result
        assert "CRDTs" in result["merged_search_prompt"]
        prompt = mock_claude.call_args[0][1]  # _retry_claude_call(models, prompt, ...)
        assert "conflict resolution" in prompt.lower()

    @patch("aido.nodes.research._retry_claude_call")
    def test_auto_analyzes_without_steering(self, mock_claude):
        from aido.nodes.research import refine_analysis_node

        mock_claude.return_value = _ok("Gap: marketplace economics are missing entirely")
        state = _make_state(
            research_prompt="",
            report_content="# Report\n\nContent about platform architecture.",
        )

        result = refine_analysis_node(state)

        assert "merged_search_prompt" in result
        prompt = mock_claude.call_args[0][1]  # _retry_claude_call(models, prompt, ...)
        assert "Skeptic" in prompt  # auto-analysis uses three reviewer perspectives

    @patch("aido.nodes.research._retry_claude_call")
    def test_returns_empty_when_no_report(self, mock_claude):
        from aido.nodes.research import refine_analysis_node

        state = _make_state(report_content="")

        result = refine_analysis_node(state)

        assert result == {}
        mock_claude.assert_not_called()

    @patch("aido.nodes.research._retry_claude_call")
    def test_graceful_on_failure(self, mock_claude):
        from aido.nodes.research import refine_analysis_node

        mock_claude.return_value = _fail("timeout")
        state = _make_state(
            report_content="# Report\n\nSome content.",
        )

        result = refine_analysis_node(state)

        assert result == {}

    @patch("aido.nodes.research._retry_claude_call")
    def test_calls_backends_correctly(self, mock_claude):
        """Verify _backends.get_active_progress and _backends.log_node_io are called without NameError."""
        from aido.nodes.research import refine_analysis_node

        mock_claude.return_value = _ok(
            "Detailed analysis of gaps in the report with enough content"
        )
        state = _make_state(
            report_content="# Report\n\nExisting content about architecture decisions.",
        )

        # This would have caught the NameError bugs — if get_active_progress or
        # log_node_io are missing the _backends. prefix, this crashes
        result = refine_analysis_node(state)

        assert "merged_search_prompt" in result


class TestCommitReportStubInjection:
    """Verify commit_report_node injects synthesis into a markered research stub.

    TASK-0 (T-1.6): commit_report_node now routes synthesis through
    write_region("body", ...) — frontmatter, context, appendix, run_history all
    preserved structurally rather than by ad-hoc string matching. Marker-less
    docs raise RegionMarkersAbsent with the escalating fix message (no legacy
    fallback survives Phase 1).
    """

    _SYNTHESIS = "## Temporal Scope\n\nPrimary: 2026.\n\n## Executive Summary\n\n1. Finding one.\n"

    _MARKERED_STUB = """\
---
title: "Test Research"
category: research
status: stub
source: stub
date: 2026-01-01
template_version: "research-1.0.0"
---

# Test Research

<!-- doc:region name="context" kind="immutable" -->

## Context

**Background:** Some background context here.

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

- **Registry ID:** R-1
- **Model:** Opus

Full prompt text here.

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""

    _UNMARKERED_STUB = """\
---
title: "Test Research Legacy"
status: stub
source: stub
---

# Test Research Legacy

Background text.

## Appendix: Research Prompt

Prompt text.
"""

    def _run_commit(self, tmp_path, stub_content, monkeypatch):
        """Write stub to tmp file, run commit_report_node, return resulting file content."""
        import subprocess

        from aido.nodes.research import commit_report_node

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
        )

        report = tmp_path / "report.md"
        report.write_text(stub_content, encoding="utf-8")

        state = _make_state(
            report_path=str(report),
            claude_findings=self._SYNTHESIS,
            merged_report=self._SYNTHESIS,
            research_prompt="test query",
        )
        commit_report_node(state)
        return report.read_text(encoding="utf-8")

    def test_markered_stub_preserves_frontmatter(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert result.startswith("---\ntitle:"), "YAML frontmatter must be preserved"

    def test_markered_stub_preserves_immutable_appendix(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert "## Appendix: Research Prompt" in result
        assert "Registry ID" in result
        assert "Full prompt text here." in result

    def test_markered_stub_preserves_immutable_context(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert "**Background:** Some background context here." in result

    def test_markered_stub_replaces_body_region_with_synthesis(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert "## Temporal Scope" in result
        assert "Primary: 2026." in result
        # Stub placeholder must be gone
        assert "(synthesis will populate)" not in result

    def test_markered_stub_body_appears_before_appendix(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        synthesis_pos = result.index("## Temporal Scope")
        appendix_pos = result.index("## Appendix:")
        assert synthesis_pos < appendix_pos

    def test_markered_stub_updates_status_in_frontmatter(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert "status: complete" in result
        assert "status: stub" not in result

    def test_markered_stub_updates_source_in_frontmatter(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        assert "source: opus-" in result
        assert "source: stub" not in result

    def test_markered_stub_appends_to_run_history_region(self, tmp_path, monkeypatch):
        result = self._run_commit(tmp_path, self._MARKERED_STUB, monkeypatch)
        # Provenance block should land inside the run_history region
        run_hist_start = result.index('<!-- doc:region name="run_history"')
        run_hist_end = result.index('<!-- /doc:region name="run_history" -->')
        provenance_pos = result.index("### Run ")
        assert run_hist_start < provenance_pos < run_hist_end

    def test_markered_stub_embeds_registry_id_in_frontmatter(self, tmp_path, monkeypatch):
        # TASK-0: registry_id is written to frontmatter on commit. Consolidated
        # here (markered stub) from the removed pre-TASK-0 test_nodes.py version.
        import subprocess

        from aido.nodes.research import commit_report_node

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
        )
        report = tmp_path / "report.md"
        report.write_text(self._MARKERED_STUB, encoding="utf-8")
        state = _make_state(
            report_path=str(report),
            claude_findings=self._SYNTHESIS,
            merged_report=self._SYNTHESIS,
            research_prompt="test query",
            registry_id="R-99",
        )
        commit_report_node(state)
        content = report.read_text(encoding="utf-8")
        assert "registry_id: R-99" in content

    def test_unmarkered_stub_raises_region_markers_absent(self, tmp_path, monkeypatch):
        """Phase 4 cutover semantics shipped at Phase 1: no legacy fallback.

        Marker-less docs raise RegionMarkersAbsent with the escalating fix message
        from inside write_region — commit_report_node lets it propagate (fail-loud).
        """
        from aido.doc_contract import RegionMarkersAbsent

        with pytest.raises(RegionMarkersAbsent) as exc:
            self._run_commit(tmp_path, self._UNMARKERED_STUB, monkeypatch)
        assert "aido migrate-doc" in str(exc.value)
        assert "aido migrate-docs" in str(exc.value)
        assert "aido migrate-all-projects" in str(exc.value)


class TestCommitReportProjectRootGuard:
    """TASK-0: commit_report must not fall through to cwd when AIDO_PROJECT_ROOT is unset.

    Without a guard, `root = os.environ.get("AIDO_PROJECT_ROOT", ".")` defaults
    to the caller's cwd — which in tests is the aido worktree itself. The
    subsequent `git add` + `git commit` then land commits on the worktree,
    corrupt its index, and leave "docs(research): aido research — ..." empty
    commits in history. Sibling bug to TASK-0 (which fixed the same pattern
    in go_graph._run_cmd but never propagated to nodes/research.commit_report).
    """

    def test_commit_report_raises_when_project_root_unset(self, tmp_path, monkeypatch):
        """commit_report must refuse to run git commands with an empty project root."""
        import subprocess

        from aido.nodes.research import commit_report_node

        monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)

        # Give the node a report file to commit, so it reaches the git block.
        report = tmp_path / "report.md"
        report.write_text("# Report\n\ncontent\n")

        state = _make_state(
            report_path=str(report),
            report_content="# Report\n\ncontent\n",
            claude_findings="# Report\n\ncontent\n",
            research_prompt="test query",
        )

        # Track only mutating git subcommands — read-only calls like
        # `git rev-parse HEAD` (used for version strings) are harmless.
        _MUTATING = {"add", "commit", "push", "rm", "reset", "checkout", "merge", "rebase"}
        mutating_calls = []
        real_run = subprocess.run

        def tracking_run(args, **kwargs):
            if args and args[0] == "git" and len(args) > 1 and args[1] in _MUTATING:
                mutating_calls.append((args, kwargs.get("cwd")))
            return real_run(args, **kwargs)

        monkeypatch.setattr(subprocess, "run", tracking_run)

        commit_report_node(state)

        assert mutating_calls == [], (
            f"commit_report must not invoke mutating git commands without "
            f"AIDO_PROJECT_ROOT; got calls: {mutating_calls}"
        )

    def test_commit_report_with_empty_string_env_also_refuses(self, tmp_path, monkeypatch):
        """Empty-string AIDO_PROJECT_ROOT must be treated the same as unset."""
        import subprocess

        from aido.nodes.research import commit_report_node

        monkeypatch.setenv("AIDO_PROJECT_ROOT", "")

        report = tmp_path / "report.md"
        report.write_text("# Report\n\ncontent\n")
        state = _make_state(
            report_path=str(report),
            report_content="# Report\n\ncontent\n",
            claude_findings="# Report\n\ncontent\n",
            research_prompt="test query",
        )

        _MUTATING = {"add", "commit", "push", "rm", "reset", "checkout", "merge", "rebase"}
        mutating_calls = []
        real_run = subprocess.run

        def tracking_run(args, **kwargs):
            if args and args[0] == "git" and len(args) > 1 and args[1] in _MUTATING:
                mutating_calls.append((args, kwargs.get("cwd")))
            return real_run(args, **kwargs)

        monkeypatch.setattr(subprocess, "run", tracking_run)

        commit_report_node(state)

        assert mutating_calls == [], (
            f"Empty AIDO_PROJECT_ROOT must be rejected just like unset; "
            f"got mutating git calls: {mutating_calls}"
        )


class TestCommitReportRunHistoryMetadata:
    """TASK-0: Run History token counts, loop count, and researcher fields must be correct
    for direct API backend runs (where the CC CLI tracker is never populated)."""

    _MARKERED_STUB = """\
---
title: "Test"
category: research
status: stub
source: stub
template_version: "research-1.0.0"
---

# Report

<!-- doc:region name="context" kind="immutable" -->

## Context

(none)

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

(none)

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""

    def _run_commit_with_token_log(self, tmp_path, monkeypatch, token_log, state_overrides=None):
        """Run commit_report_node with given token_log; return written report content."""
        import subprocess

        from aido.nodes.research import commit_report_node

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
        )

        report = tmp_path / "report.md"
        report.write_text(self._MARKERED_STUB, encoding="utf-8")

        state = _make_state(
            report_path=str(report),
            claude_findings="## Temporal Scope\n\nPrimary: 2026.\n",
            merged_report="## Temporal Scope\n\nPrimary: 2026.\n",
            research_prompt="test query",
            token_usage_log=token_log,
        )
        if state_overrides:
            state.update(state_overrides)
        commit_report_node(state)
        return report.read_text(encoding="utf-8")

    def test_token_counts_from_token_log_when_tracker_empty(self, tmp_path, monkeypatch):
        """Token totals in Run History come from token_usage_log, not tracker.totals."""
        from unittest.mock import patch

        from aido import nodes as _nodes_pkg

        token_log = [
            {
                "input_tokens": 5000,
                "output_tokens": 12000,
                "model": "claude-opus-4-6",
                "node": "researcher_node",
            },
            {
                "input_tokens": 1200,
                "output_tokens": 3000,
                "model": "claude-opus-4-6",
                "node": "round_synthesis_node",
            },
        ]

        # Ensure the CC CLI tracker returns nothing (simulates API backend run)
        with patch.object(_nodes_pkg.research._backends, "get_active_tracker", return_value=None):
            content = self._run_commit_with_token_log(tmp_path, monkeypatch, token_log)

        assert "6,200 in" in content, f"Expected 6,200 in from token_log; got:\n{content}"
        assert "15,000 out" in content, f"Expected 15,000 out from token_log; got:\n{content}"

    def test_token_counts_not_near_zero_for_real_run(self, tmp_path, monkeypatch):
        """Near-zero token counts (the TASK-0 regression) must not appear when token_log has data."""
        from unittest.mock import patch

        from aido import nodes as _nodes_pkg

        token_log = [
            {
                "input_tokens": 27000,
                "output_tokens": 80000,
                "model": "claude-opus-4-6",
                "node": "n1",
            },
        ]

        with patch.object(_nodes_pkg.research._backends, "get_active_tracker", return_value=None):
            content = self._run_commit_with_token_log(tmp_path, monkeypatch, token_log)

        # Should NOT show near-zero counts like "27 in / 2,796 out"
        assert "27,000 in" in content or "27000" in content, (
            f"Expected actual token counts; near-zero regression detected:\n{content}"
        )

    def test_loop_count_uses_round_number_when_set(self, tmp_path, monkeypatch):
        """Loops line uses round_number (T-10 rounds) when available, not just current_loop."""
        content = self._run_commit_with_token_log(
            tmp_path,
            monkeypatch,
            [],
            state_overrides={"round_number": 2, "current_loop": 1, "max_loops": 2},
        )
        assert "**Loops**: 2" in content, (
            f"Expected '**Loops**: 2' using round_number=2; got:\n{content}"
        )

    def test_researcher_subfields_omitted_when_not_populated(self, tmp_path, monkeypatch):
        """Model sub-fields (Brief/Search/Analysis/Compile) are omitted when not in run_stats."""
        content = self._run_commit_with_token_log(
            tmp_path,
            monkeypatch,
            [],
            state_overrides={"run_stats": {}},
        )
        # Should not show '?' placeholders for model sub-fields
        assert "Brief: ?" not in content, f"Unexpected '?' sub-fields in Run History:\n{content}"
        assert "Search: ?" not in content, f"Unexpected '?' sub-fields in Run History:\n{content}"
