"""Tests for research graph node functions.

Each node is tested in isolation by mocking invoke_claude, invoke_gemini,
and invoke_with_fallback. Tests verify state reads/writes, error handling,
and multi-phase logic without calling real AI backends.
"""

from unittest.mock import MagicMock, patch

import pytest

from aido.cli_backends import CLIResponse
from aido.graphs import _step_wrap
from aido.research_config import ResearchConfig, SynthesisConfig


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch):
    """Clear real API keys so make_backend() uses CLIBridgeBackend.

    These tests mock invoke_with_fallback, which is the CC Agent path.
    If any real API credential is set, make_backend() returns _APIBackend /
    _VertexBackend / RoutingBackend which bypasses the mock entirely and makes
    real calls (403 model_access_denied in CI). Clear ALL of them — including
    the ANTHROPIC_FOUNDRY_API_KEY_1 primary and the Foundry base URL, which the
    sandbox exports and the original fixture missed.
    """
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)


# --- Helpers ---


def _ok(
    content="Detailed test response with sufficient content for validation.",
    model="test-model",
    backend="claude-code",
):
    """Quick successful CLIResponse."""
    return CLIResponse(
        content=content,
        model=model,
        backend=backend,
        success=True,
        usage={"input_tokens": 100, "output_tokens": 50},
        duration_ms=1000,
    )


def _fail(error="test error"):
    """Quick failed CLIResponse."""
    return CLIResponse(content="", model="test-model", backend="test", success=False, error=error)


# --- read_jira_for_research_node ---


class TestReadJiraForResearchNode:
    """Tests for read_jira_for_research_node."""

    def test_returns_empty_when_no_jira_key(self, test_research_state):
        from aido.nodes import read_jira_for_research_node

        state = {**test_research_state, "jira_key": ""}
        result = read_jira_for_research_node(state)
        assert result["jira_description"] == ""
        assert result["epic_description"] == ""

    @patch("aido.nodes.research.call_turn")
    def test_parses_structured_response(self, mock_claude, test_research_state):
        from aido.nodes import read_jira_for_research_node

        mock_claude.return_value = _ok(
            "DESCRIPTION:\nBuild the economy system\n\nEPIC:\nWeb-first platform migration"
        )
        state = {**test_research_state, "jira_key": "HEG-42"}
        result = read_jira_for_research_node(state)
        assert "Build the economy system" in result["jira_description"]
        assert "Web-first platform migration" in result["epic_description"]

    @patch("aido.nodes.research.call_turn")
    def test_handles_no_epic(self, mock_claude, test_research_state):
        from aido.nodes import read_jira_for_research_node

        mock_claude.return_value = _ok("DESCRIPTION:\nSome task\n\nEPIC:\nnone")
        state = {**test_research_state, "jira_key": "HEG-42"}
        result = read_jira_for_research_node(state)
        assert "Some task" in result["jira_description"]
        assert result["epic_description"] == ""

    @patch("aido.nodes.research.call_turn")
    def test_falls_back_on_unstructured_response(self, mock_claude, test_research_state):
        from aido.nodes import read_jira_for_research_node

        mock_claude.return_value = _ok("Just a plain text description without sections")
        state = {**test_research_state, "jira_key": "HEG-42"}
        result = read_jira_for_research_node(state)
        assert "plain text description" in result["jira_description"]

    @patch("aido.nodes.research.call_turn")
    def test_returns_empty_on_failure(self, mock_claude, test_research_state):
        from aido.nodes import read_jira_for_research_node

        mock_claude.return_value = _fail("Jira unavailable")
        state = {**test_research_state, "jira_key": "HEG-42"}
        result = read_jira_for_research_node(state)
        assert result["jira_description"] == ""
        assert result["epic_description"] == ""


# --- claude_researcher_node ---


class TestClaudeResearchNode:
    """Tests for claude_researcher_node — the 3-phase research engine."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_three_phase_success(self, mock_fallback, test_research_state):
        """Verify all 3 phases execute: brief → search+analysis → compile."""
        mock_fallback.side_effect = [
            # Phase 1: search brief
            _ok("QUERY: testing patterns\nEXPECTS: best practices\nWHY: core topic"),
            # Phase 2a: Gemini search
            _ok("Found 5 sources about LangGraph testing...", backend="gemini-cli"),
            # Phase 2b: Claude analysis → DONE
            _ok("DONE: findings are comprehensive enough to compile"),
            # Phase 3: compile
            _ok("# Research Report\n## Testing Patterns\nDetailed findings here..."),
        ]
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        assert result["claude_findings"]
        assert "Research Report" in result["claude_findings"]
        assert mock_fallback.call_count == 4

    @patch("aido.research_config.invoke_with_fallback")
    def test_search_more_continues_loop(self, mock_fallback, test_research_state):
        """SEARCH_MORE action should trigger another search round."""
        mock_fallback.side_effect = [
            # Phase 1: brief
            _ok("QUERY: topic A\nEXPECTS: info\nWHY: needed"),
            # Round 1: search
            _ok("First round findings", backend="gemini-cli"),
            # Round 1: analysis → SEARCH_MORE
            _ok("SEARCH_MORE: topic B needs investigation"),
            # Round 2: search
            _ok("Second round findings", backend="gemini-cli"),
            # Round 2: analysis → DONE
            _ok("DONE: comprehensive now"),
            # Phase 3: compile
            _ok("# Complete report with both rounds"),
        ]
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        assert result["claude_findings"]
        assert result["run_stats"]["claude_search_iterations"] == 2

    @patch("aido.research_config.invoke_with_fallback")
    def test_brief_failure_returns_error(self, mock_fallback, test_research_state):
        """If the search brief fails, return error immediately."""
        mock_fallback.return_value = _fail("all models exhausted")
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        assert "error" in result["claude_findings"].lower()
        assert result["run_stats"].get("claude_error")

    @patch("aido.research_config.invoke_with_fallback")
    def test_search_failure_stops_loop(self, mock_fallback, test_research_state):
        """If Gemini search fails, stop iterating and compile what we have."""
        mock_fallback.side_effect = [
            # Phase 1: brief
            _ok("QUERY: test\nEXPECTS: info\nWHY: needed"),
            # Phase 2: search fails
            _fail("gemini timeout"),
            # Phase 3: compile (falls back to raw findings)
            _ok("# Report from limited findings"),
        ]
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        assert result["claude_findings"]

    @patch("aido.research_config.invoke_with_fallback")
    def test_tracks_run_stats(self, mock_fallback, test_research_state):
        """Verify run_stats captures models and iteration counts."""
        mock_fallback.side_effect = [
            _ok("QUERY: test\nEXPECTS: x\nWHY: y", model="sonnet"),
            _ok("search results", model="gemini-2.5-flash", backend="gemini-cli"),
            _ok("DONE: good enough", model="opus"),
            _ok("# Final report", model="sonnet"),
        ]
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        stats = result["run_stats"]
        assert stats["claude_brief_model"] == "sonnet"
        assert stats["claude_search_model"] == "gemini-2.5-flash"
        assert stats["claude_search_iterations"] == 1
        assert stats["claude_compile_model"] == "sonnet"

    @patch("aido.research_config.invoke_with_fallback")
    def test_analysis_uses_max_turns_gte_2(self, mock_fallback, test_research_state):
        """Regression: analysis call must use max_turns >= 2 to avoid error_max_turns with tool-using models."""
        mock_fallback.side_effect = [
            _ok("QUERY: test\nEXPECTS: x\nWHY: y"),
            _ok("search results", backend="gemini-cli"),
            _ok("DONE: good enough"),
            _ok("# Final report"),
        ]
        from aido.nodes import claude_researcher_node

        claude_researcher_node(test_research_state)
        # Call 3 is analysis (brief=0, search=1, analysis=2, compile=3)
        analysis_call = mock_fallback.call_args_list[2]
        assert analysis_call.kwargs.get("max_turns", 1) >= 2

    @patch("aido.research_config.invoke_with_fallback")
    def test_compile_uses_max_turns_gte_2(self, mock_fallback, test_research_state):
        """Regression: compile call must use max_turns >= 2."""
        mock_fallback.side_effect = [
            _ok("QUERY: test\nEXPECTS: x\nWHY: y"),
            _ok("search results", backend="gemini-cli"),
            _ok("DONE: good enough"),
            _ok("# Final report"),
        ]
        from aido.nodes import claude_researcher_node

        claude_researcher_node(test_research_state)
        compile_call = mock_fallback.call_args_list[3]
        assert compile_call.kwargs.get("max_turns", 1) >= 2

    @patch("aido.research_config.invoke_with_fallback")
    def test_respects_max_search_iterations(self, mock_fallback, test_research_state):
        """Loop should stop at max_search_iterations even if Claude says SEARCH_MORE."""
        # test_config has max_search_iterations=2
        responses = [
            # Brief
            _ok("QUERY: test\nEXPECTS: x\nWHY: y"),
            # Round 1: search + analysis (SEARCH_MORE)
            _ok("round 1 results", backend="gemini-cli"),
            _ok("SEARCH_MORE: need more"),
            # Round 2: search + analysis (SEARCH_MORE again — but at limit)
            _ok("round 2 results", backend="gemini-cli"),
            _ok("SEARCH_MORE: still want more"),
            # Compile (should happen after max iterations)
            _ok("# Final compiled report"),
        ]
        mock_fallback.side_effect = responses
        from aido.nodes import claude_researcher_node

        result = claude_researcher_node(test_research_state)
        assert result["run_stats"]["claude_search_iterations"] == 2


# --- gemini_researcher_node ---


class TestGeminiResearchNode:
    """Tests for gemini_researcher_node."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_basic_research(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _ok(
            "Comprehensive research findings from web search with 5 sources",
            model="gemini-2.5-flash",
            backend="gemini-cli",
        )
        from aido.nodes import gemini_researcher_node

        result = gemini_researcher_node(test_research_state)
        assert "research findings" in result["gemini_findings"]
        assert result["run_stats"]["gemini_passes"] == 1

    @patch("aido.research_config.invoke_with_fallback")
    def test_solo_mode_skips_entirely(self, mock_fallback, test_research_state):
        """In solo mode, gemini_researcher_node returns empty immediately."""
        state = {**test_research_state}
        state["research_config"]["mode"] = "solo"
        from aido.nodes import gemini_researcher_node

        result = gemini_researcher_node(state)
        assert result["gemini_findings"] == ""
        assert result["run_stats"]["gemini_skipped"] is True
        mock_fallback.assert_not_called()

    @patch("aido.research_config.invoke_with_fallback")
    def test_failure_returns_error_message(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _fail("all gemini models exhausted")
        from aido.nodes import gemini_researcher_node

        result = gemini_researcher_node(test_research_state)
        assert "error" in result["gemini_findings"].lower()

    @patch("aido.research_config.invoke_with_fallback")
    def test_tracks_model_in_stats(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _ok(
            "Results from gemini flash model with adequate content",
            model="gemini-2.5-flash",
            backend="gemini-cli",
        )
        from aido.nodes import gemini_researcher_node

        result = gemini_researcher_node(test_research_state)
        assert result["run_stats"]["gemini_model"] == "gemini-2.5-flash"


# --- merge_findings_node ---


class TestSynthesisNode:
    """Tests for merge_findings_node."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_synthesizes_both_sources(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _ok("# Unified Report\nMerged findings from both sources")
        state = {
            **test_research_state,
            "claude_findings": "Claude found X about testing",
            "gemini_findings": "Gemini found Y about integration",
        }
        from aido.nodes import merge_findings_node

        result = merge_findings_node(state)
        assert "Unified Report" in result["merged_report"]
        assert result["current_loop"] == 2  # incremented from 1
        assert result["report_content"]  # fed back for next loop
        assert result["loop_history"]  # accumulated

    @patch("aido.research_config.invoke_with_fallback")
    def test_writes_report_to_disk(self, mock_fallback, test_research_state, tmp_report):
        mock_fallback.return_value = _ok("# Updated report with new findings and details")
        state = {
            **test_research_state,
            "claude_findings": "New Claude findings",
            "gemini_findings": "New Gemini findings",
            "report_path": tmp_report,
            "report_content": "# Old report",
        }
        from aido.nodes import merge_findings_node

        merge_findings_node(state)
        # Report should be written to disk
        with open(tmp_report) as f:
            on_disk = f.read()
        assert "Updated report" in on_disk or "Run History" in on_disk

    @patch("aido.research_config.invoke_with_fallback")
    def test_returns_error_on_failure(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _fail("synthesis model unavailable")
        state = {
            **test_research_state,
            "claude_findings": "findings",
            "gemini_findings": "more findings",
        }
        from aido.nodes import merge_findings_node

        result = merge_findings_node(state)
        assert "error" in result["merged_report"].lower()

    @patch("aido.research_config.invoke_with_fallback")
    def test_includes_history_in_prompt_for_loop_2(self, mock_fallback, test_research_state):
        mock_fallback.return_value = _ok("# Loop 2 synthesis with integrated history")
        state = {
            **test_research_state,
            "current_loop": 2,
            "loop_history": "## Loop 1 Synthesis\nPrevious findings about topic A",
            "claude_findings": "New loop 2 Claude findings",
            "gemini_findings": "New loop 2 Gemini findings",
        }
        from aido.nodes import merge_findings_node

        merge_findings_node(state)
        # Should have passed history in the prompt
        prompt_arg = mock_fallback.call_args[0][2]  # prompt is 3rd positional arg
        assert "Previous" in prompt_arg or "Loop 1" in prompt_arg


# --- _summarize_history ---


class TestSummarizeHistory:
    """Tests for _summarize_history helper."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_loop_1_returns_raw_without_claude_call(self, mock_fallback):
        """Loop 1 should return raw history without calling Claude."""
        from aido.nodes import _summarize_history
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        result = _summarize_history("", "New synthesis content here.", 1, cfg)
        assert "Loop 1 Synthesis" in result
        assert "New synthesis" in result
        mock_fallback.assert_not_called()

    @patch("aido.research_config.invoke_with_fallback")
    def test_loop_2_calls_claude_to_summarize(self, mock_fallback):
        """Loop 2+ should call Claude to summarize accumulated history."""
        mock_fallback.return_value = _ok(
            "## Key Findings\n- Finding A from loop 1\n- Finding B from loop 2\n\n"
            "## Gaps Filled\n- Gap X resolved\n\n## Open Questions\n- Q1 remains"
        )
        from aido.nodes import _summarize_history
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        result = _summarize_history(
            "## Loop 1 Synthesis\nPrevious findings about topic A",
            "Loop 2 synthesis with new discoveries",
            2,
            cfg,
        )
        assert "Key Findings" in result
        mock_fallback.assert_called_once()
        # Verify prompt asks for structured summary
        prompt_arg = mock_fallback.call_args[0][2]
        assert "Condense" in prompt_arg
        assert "Key Findings" in prompt_arg

    @patch("aido.research_config.invoke_with_fallback")
    def test_falls_back_to_truncation_on_failure(self, mock_fallback):
        """Should fall back to naive truncation if Claude call fails."""
        mock_fallback.return_value = _fail("timeout")
        from aido.nodes import _summarize_history
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()
        result = _summarize_history(
            "## Loop 1 Synthesis\nPrevious findings",
            "Loop 2 new findings",
            2,
            cfg,
        )
        # Should still have history content (from fallback truncation)
        assert "Loop 1" in result or "Loop 2" in result

    @patch("aido.research_config.invoke_with_fallback")
    def test_merge_findings_node_uses_summarize_for_non_final_loop(
        self,
        mock_fallback,
        test_research_state,
    ):
        """merge_findings_node should summarize history when more loops remain."""
        mock_fallback.return_value = _ok("# Good synthesis with enough content for validation")
        # Override to solo mode so empty gemini doesn't trigger dual-mode guard
        from aido.research_config import ResearchConfig

        solo_cfg = ResearchConfig.from_dict(
            {**test_research_state["research_config"], "mode": "solo"}
        )
        state = {
            **test_research_state,
            "current_loop": 1,
            "max_loops": 3,  # More loops to come
            "claude_findings": "Claude found important things",
            "gemini_findings": "",
            "research_config": solo_cfg.to_dict(),
        }
        from aido.nodes import merge_findings_node

        result = merge_findings_node(state)
        assert result["loop_history"]
        # Loop 1 uses raw history (no Claude summarization call needed)
        # So only 1 call: synthesis itself
        assert mock_fallback.call_count == 1

    @patch("aido.research_config.invoke_with_fallback")
    def test_merge_findings_node_summarizes_on_loop_2_with_more_loops(
        self,
        mock_fallback,
        test_research_state,
    ):
        """merge_findings_node should call Claude to summarize on loop 2 when loop 3 remains."""
        mock_fallback.return_value = _ok("# Synthesis with structured summary of all key findings")
        from aido.research_config import ResearchConfig

        solo_cfg = ResearchConfig.from_dict(
            {**test_research_state["research_config"], "mode": "solo"}
        )
        state = {
            **test_research_state,
            "current_loop": 2,
            "max_loops": 3,
            "loop_history": "## Loop 1 Synthesis\nPrevious findings about topic A",
            "claude_findings": "Loop 2 new findings",
            "gemini_findings": "",
            "research_config": solo_cfg.to_dict(),
        }
        from aido.nodes import merge_findings_node

        result = merge_findings_node(state)
        assert result["loop_history"]
        # 2 calls: synthesis + summarize_history
        assert mock_fallback.call_count == 2

    @patch("aido.research_config.invoke_with_fallback")
    def test_merge_findings_node_skips_summarize_for_final_loop(
        self,
        mock_fallback,
        test_research_state,
    ):
        """merge_findings_node should skip summarization on the last loop."""
        mock_fallback.return_value = _ok(
            "# Final loop synthesis with detailed findings and results"
        )
        from aido.research_config import ResearchConfig

        solo_cfg = ResearchConfig.from_dict(
            {**test_research_state["research_config"], "mode": "solo"}
        )
        state = {
            **test_research_state,
            "current_loop": 2,
            "max_loops": 2,  # This is the last loop
            "claude_findings": "Final findings",
            "gemini_findings": "",
            "research_config": solo_cfg.to_dict(),
        }
        from aido.nodes import merge_findings_node

        merge_findings_node(state)
        # Should only call Claude once (for synthesis, not summarization)
        assert mock_fallback.call_count == 1


# --- commit_report_node ---


class TestCommitReportNode:
    """Tests for commit_report_node."""

    # NOTE: markered-doc commit_report behavior (synthesis body-write, provenance
    # in the run_history region, registry_id in frontmatter) is covered
    # comprehensively in tests/test_nodes_research.py::TestCommitReport against a
    # real doc:region-markered stub. The pre-TASK-0 unmarked-doc
    # versions that used to live here were removed as stale duplicates.

    @patch("aido.nodes.research.subprocess.run")
    def test_handles_git_failure_gracefully(self, mock_run, test_research_state, tmp_report):
        from langgraph.types import Command

        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="not a git repo")
        state = {
            **test_research_state,
            "report_path": tmp_report,
            "run_stats": {},
        }
        from aido.nodes import commit_report_node

        # Should not raise — git failure is non-blocking; returns Command
        result = commit_report_node(state)
        assert isinstance(result, Command)

    def test_skips_when_no_report_path(self, test_research_state):
        from langgraph.types import Command

        state = {**test_research_state, "report_path": ""}
        from aido.nodes import commit_report_node

        result = commit_report_node(state)
        assert isinstance(result, Command)


# --- _prompt_style_instructions ---


class TestPromptStyleInstructions:
    """Tests for _prompt_style_instructions helper."""

    def test_brief_style(self, test_config):
        from aido.nodes import _prompt_style_instructions

        result = _prompt_style_instructions(test_config)
        assert isinstance(result, dict)
        assert "source_format" in result
        assert "compile_detail" in result
        assert "search_breadth" in result
        assert "citation" in result

    def test_returns_strings(self):
        from aido.nodes import _prompt_style_instructions
        from aido.research_config import ResearchConfig

        cfg = ResearchConfig()  # standard defaults
        result = _prompt_style_instructions(cfg)
        for key in ("source_format", "compile_detail", "search_breadth"):
            assert isinstance(result[key], str)
            assert len(result[key]) > 0

    def test_citation_strict(self):
        from aido.nodes import _prompt_style_instructions
        from aido.research_config import PromptStyleConfig, ResearchConfig

        cfg = ResearchConfig(prompt_style=PromptStyleConfig(citation_mode="strict"))
        result = _prompt_style_instructions(cfg)
        assert "EVERY factual claim" in result["citation"]
        assert "[UNSOURCED]" in result["citation"]

    def test_citation_standard(self):
        from aido.nodes import _prompt_style_instructions
        from aido.research_config import PromptStyleConfig, ResearchConfig

        cfg = ResearchConfig(prompt_style=PromptStyleConfig(citation_mode="standard"))
        result = _prompt_style_instructions(cfg)
        assert "source URLs" in result["citation"]
        assert "[UNSOURCED]" in result["citation"]

    def test_citation_off(self):
        from aido.nodes import _prompt_style_instructions
        from aido.research_config import PromptStyleConfig, ResearchConfig

        cfg = ResearchConfig(prompt_style=PromptStyleConfig(citation_mode="off"))
        result = _prompt_style_instructions(cfg)
        assert result["citation"] == ""


# --- _get_research_config ---


class TestGetResearchConfig:
    """Tests for _get_research_config helper."""

    def test_returns_config_from_state(self, test_research_state):
        from aido.nodes import _get_research_config

        cfg = _get_research_config(test_research_state)
        assert cfg.claude_researcher.initial_queries == 2  # test fixture value

    def test_returns_defaults_when_no_config_in_state(self):
        from aido.nodes import _get_research_config

        cfg = _get_research_config({})
        assert cfg.mode == "solo"
        assert cfg.claude_researcher.initial_queries == 4  # dataclass default


# --- _build_research_context ---


class TestBuildResearchContext:
    """Tests for _build_research_context helper."""

    def test_includes_project_context(self, test_research_state):
        from aido.nodes import _build_research_context

        result = _build_research_context(test_research_state)
        assert "Project Context" in result

    def test_includes_jira_description_when_present(self, test_research_state):
        from aido.nodes import _build_research_context

        state = {**test_research_state, "jira_description": "Build economy system"}
        result = _build_research_context(state)
        assert "Build economy system" in result

    def test_includes_epic_description_when_present(self, test_research_state):
        from aido.nodes import _build_research_context

        state = {**test_research_state, "epic_description": "Web-first platform"}
        result = _build_research_context(state)
        assert "Web-first platform" in result

    def test_tier_none_returns_empty(self, test_research_state):
        from aido.nodes import _build_research_context

        result = _build_research_context(test_research_state, tier="none")
        assert result == ""

    def test_tier_brief_returns_short_string(self, test_research_state):
        from aido.nodes import _build_research_context

        result = _build_research_context(test_research_state, tier="brief")
        assert len(result) < 200  # brief = short or empty

    def test_tier_standard_excludes_jira(self, test_research_state):
        from aido.nodes import _build_research_context

        state = {
            **test_research_state,
            "jira_description": "Build economy",
            "epic_description": "Web platform",
        }
        result = _build_research_context(state, tier="standard")
        assert "Project Context" in result
        assert "Build economy" not in result
        assert "Web platform" not in result

    def test_tier_thorough_includes_jira(self, test_research_state):
        from aido.nodes import _build_research_context

        state = {
            **test_research_state,
            "jira_description": "Build economy",
            "epic_description": "Web platform",
        }
        result = _build_research_context(state, tier="thorough")
        assert "Project Context" in result
        assert "Build economy" in result
        assert "Web platform" in result


# --- _step_wrap (test mode) ---


class TestStepWrap:
    """Tests for _step_wrap — the test-mode node wrapper."""

    def test_passes_through_when_test_mode_off(self):
        """Without test_mode, wrapper acts as a transparent passthrough."""

        def my_node(state):
            return {"result": "done"}

        wrapped = _step_wrap(my_node, "my_node")
        result = wrapped({"test_mode": False})
        assert result == {"result": "done"}

    def test_passes_through_when_test_mode_missing(self):
        """Without test_mode key in state, wrapper acts as passthrough."""

        def my_node(state):
            return {"result": "done"}

        wrapped = _step_wrap(my_node, "my_node")
        result = wrapped({})
        assert result == {"result": "done"}

    def test_calls_interrupt_when_test_mode_on(self):
        """With test_mode=True, wrapper calls interrupt() after node completes."""

        def my_node(state):
            return {"output": "node completed"}

        wrapped = _step_wrap(my_node, "my_node")

        with patch("langgraph.types.interrupt") as mock_interrupt:
            result = wrapped({"test_mode": True})

        assert result == {"output": "node completed"}
        mock_interrupt.assert_called_once()
        call_payload = mock_interrupt.call_args[0][0]
        assert call_payload["type"] == "test_gate"
        assert call_payload["node"] == "my_node"
        assert "output" in call_payload["summary"]

    def test_preserves_function_name(self):
        def my_node(state):
            return {}

        wrapped = _step_wrap(my_node, "my_node")
        assert wrapped.__name__ == "my_node"


# --- _run_shell ---


class TestRunShell:
    """Tests for _run_shell helper."""

    def test_success_returns_stdout(self):
        from aido.nodes import _run_shell

        result = _run_shell("echo hello")
        assert result == "hello"

    def test_nonzero_exit_includes_exit_code(self):
        from aido.nodes import _run_shell

        result = _run_shell("exit 42")
        assert "[EXIT CODE 42]" in result

    def test_timeout_returns_timeout_message(self):
        from aido.nodes import _run_shell

        result = _run_shell("sleep 10", timeout=1)
        assert "[TIMEOUT" in result


# --- _generate_uat_summary ---


class TestGenerateUatSummary:
    """Tests for _generate_uat_summary helper."""

    @patch("aido.nodes.common.call_turn")
    def test_returns_formatted_summary(self, mock_call):
        from aido.nodes import _generate_uat_summary

        mock_call.return_value = _ok(
            "| # | Test | Status |\n|---|------|--------|\n| 1 | test_foo | PASS |"
        )
        result = _generate_uat_summary(
            jira_key="HEG-42",
            branch="feature/HEG-42-test",
            spec="Build the thing",
            check_results="222 passed",
            files_changed="nodes.py\ncli.py",
            invoke=MagicMock(),
        )
        assert "test_foo" in result
        assert "PASS" in result

    @patch("aido.nodes.common.call_turn")
    def test_returns_error_on_failure(self, mock_call):
        from aido.nodes import _generate_uat_summary

        mock_call.return_value = _fail("timeout")
        result = _generate_uat_summary(
            jira_key="HEG-42",
            branch="feature/HEG-42-test",
            spec="Build it",
            check_results="ok",
            files_changed="f.py",
            invoke=MagicMock(),
        )
        assert "[UAT summary generation failed" in result


# --- write_research_to_jira_node ---


class TestWriteResearchToJiraNode:
    """Tests for write_research_to_jira_node."""

    def test_returns_false_when_no_jira_key(self, test_research_state):
        from aido.nodes import write_research_to_jira_node

        state = {**test_research_state, "jira_key": "", "merged_report": "findings"}
        result = write_research_to_jira_node(state)
        assert result["jira_success"] is False

    def test_returns_false_when_no_synthesis(self, test_research_state):
        from aido.nodes import write_research_to_jira_node

        state = {**test_research_state, "jira_key": "HEG-42", "merged_report": ""}
        result = write_research_to_jira_node(state)
        assert result["jira_success"] is False

    @patch("aido.nodes.research.call_turn")
    def test_returns_true_on_success(self, mock_claude, test_research_state):
        from aido.nodes import write_research_to_jira_node

        mock_claude.return_value = _ok("Updated description with research findings")
        state = {
            **test_research_state,
            "jira_key": "HEG-42",
            "merged_report": "# Research findings\nImportant stuff here",
        }
        result = write_research_to_jira_node(state)
        assert result["jira_success"] is True
        # Should have called Claude 3 times: read, merge, update
        assert mock_claude.call_count == 3

    @patch("aido.nodes.research.call_turn")
    def test_returns_false_on_read_failure(self, mock_claude, test_research_state):
        from aido.nodes import write_research_to_jira_node

        mock_claude.return_value = _fail("Jira unavailable")
        state = {
            **test_research_state,
            "jira_key": "HEG-42",
            "merged_report": "findings",
        }
        result = write_research_to_jira_node(state)
        assert result["jira_success"] is False


# --- R8: merge_findings_node uses config max_history ---


class TestSynthesisNodeMaxHistory:
    """R8: merge_findings_node should use cfg.context.max_history for trim_history."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_synthesis_passes_max_history_to_trim(
        self, mock_fallback, test_research_state, tmp_report
    ):
        """trim_history should be called with cfg.context.max_history, not the hardcoded default."""
        mock_fallback.return_value = _ok("Synthesized report content here with enough length.")
        state = {
            **test_research_state,
            "claude_findings": "Claude found things",
            "gemini_findings": "Gemini found things",
            "report_path": tmp_report,
            "current_loop": 1,
            "loop_history": "some prior history " * 100,
        }
        # Set a custom max_history in config
        cfg = dict(state["research_config"])
        cfg["context"] = {**cfg.get("context", {}), "max_history": 5000}
        state["research_config"] = cfg

        with patch(
            "aido.cli_backends.trim_history",
            wraps=__import__("aido.cli_backends", fromlist=["trim_history"]).trim_history,
        ) as mock_trim:
            from aido.nodes import merge_findings_node

            merge_findings_node(state)
            mock_trim.assert_called_once()
            _, kwargs = mock_trim.call_args
            assert kwargs.get("max_chars") == 5000


# --- R9: _build_loop_run_details includes gemini-api backend ---


class TestBuildLoopRunDetailsGeminiApi:
    """R9: _build_loop_run_details should include gemini-api backend in token usage."""

    def test_includes_gemini_api_usage(self):
        from aido.cli_backends import UsageTracker
        from aido.nodes import _build_loop_run_details

        tracker = UsageTracker()
        tracker.totals = {
            "claude-code": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "calls": 2,
                "duration_ms": 5000,
            },
            "gemini-api": {
                "input_tokens": 500,
                "output_tokens": 100,
                "calls": 1,
                "duration_ms": 3000,
            },
        }
        result = _build_loop_run_details(1, {}, tracker)
        assert "Gemini API" in result or "gemini-api" in result.lower()
        assert "500" in result  # input tokens
        assert "100" in result  # output tokens


# --- Dual-mode synthesis guard ---


class TestSynthesisDualModeGuard:
    """Tests for dual-mode synthesis guard — refuse to synthesize with only one researcher."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_dual_mode_aborts_when_gemini_fails(self, mock_invoke, test_research_state):
        from aido.nodes import merge_findings_node

        state = {
            **test_research_state,
            "research_config": {**test_research_state["research_config"], "mode": "dual"},
            "claude_findings": "Real Claude findings with good content.",
            "gemini_findings": "[Gemini error: all passes failed]",
        }
        result = merge_findings_node(state)
        assert "Synthesis aborted" in result["merged_report"]
        assert "Gemini" in result["merged_report"]
        mock_invoke.assert_not_called()  # Should not attempt LLM synthesis

    @patch("aido.research_config.invoke_with_fallback")
    def test_dual_mode_aborts_when_claude_fails(self, mock_invoke, test_research_state):
        from aido.nodes import merge_findings_node

        state = {
            **test_research_state,
            "research_config": {**test_research_state["research_config"], "mode": "dual"},
            "claude_findings": "",
            "gemini_findings": "Real Gemini findings.",
        }
        result = merge_findings_node(state)
        assert "Synthesis aborted" in result["merged_report"]
        assert "Claude" in result["merged_report"]

    @patch("aido.research_config.invoke_with_fallback")
    def test_dual_mode_aborts_when_both_fail(self, mock_invoke, test_research_state):
        from aido.nodes import merge_findings_node

        state = {
            **test_research_state,
            "research_config": {**test_research_state["research_config"], "mode": "dual"},
            "claude_findings": "[Claude plan error: timed out]",
            "gemini_findings": "",
        }
        result = merge_findings_node(state)
        assert "Synthesis aborted" in result["merged_report"]
        assert "Claude" in result["merged_report"]
        assert "Gemini" in result["merged_report"]

    @patch("aido.research_config.invoke_with_fallback")
    def test_solo_mode_allows_empty_gemini(self, mock_invoke, test_research_state):
        from aido.nodes import merge_findings_node

        mock_invoke.return_value = _ok("Synthesized content from solo mode.")
        state = {
            **test_research_state,
            "research_config": {**test_research_state["research_config"], "mode": "solo"},
            "claude_findings": "Real Claude findings.",
            "gemini_findings": "",
            "report_path": "",
        }
        result = merge_findings_node(state)
        # Should proceed normally, not abort
        assert "Synthesis aborted" not in result.get("merged_report", "")

    @patch("aido.research_config.invoke_with_fallback")
    def test_dual_mode_proceeds_when_both_succeed(self, mock_invoke, test_research_state):
        from aido.nodes import merge_findings_node

        mock_invoke.return_value = _ok("Merged synthesis from both researchers.")
        state = {
            **test_research_state,
            "research_config": {**test_research_state["research_config"], "mode": "dual"},
            "claude_findings": "Real Claude findings.",
            "gemini_findings": "Real Gemini findings.",
            "report_path": "",
        }
        result = merge_findings_node(state)
        assert "Synthesis aborted" not in result.get("merged_report", "")


# --- _retry_wrap ---


class TestRetryClaudeCallZeroOutput:
    """Tests for _retry_claude_call zero-output guard."""

    @patch("aido.research_config.invoke_with_fallback")
    def test_zero_output_timeout_skips_remaining_retries(self, mock_fallback):
        """If timeout produces 0 output, skip retries (process was stuck)."""
        from aido.nodes import _retry_claude_call

        mock_fallback.return_value = CLIResponse(
            content="",
            model="opus",
            backend="claude-code",
            success=False,
            error="Claude Code CLI timed out (900s)",
        )
        result = _retry_claude_call(
            ["opus", "sonnet"],
            "prompt",
            node_name="synthesis",
            retries=2,
            timeout_s=900,
        )
        assert not result.success
        # Should only call once — 0 output means stuck, don't waste time retrying
        assert mock_fallback.call_count == 1

    @patch("aido.research_config.invoke_with_fallback")
    def test_partial_output_timeout_retries(self, mock_fallback):
        """If timeout produces partial output, retry (process was slow, not stuck)."""
        from aido.nodes import _retry_claude_call

        responses = [
            CLIResponse(
                content="Started generating a research synthesis...",
                model="opus",
                backend="claude-code",
                success=False,
                error="Claude Code CLI timed out (900s)",
            ),
            CLIResponse(
                content="# Full synthesis with enough content for validation",
                model="opus",
                backend="claude-code",
                success=True,
            ),
        ]
        mock_fallback.side_effect = responses
        result = _retry_claude_call(
            ["opus", "sonnet"],
            "prompt",
            node_name="synthesis",
            retries=2,
            timeout_s=900,
        )
        assert result.success
        assert mock_fallback.call_count == 2

    @patch("aido.research_config.invoke_with_fallback")
    def test_non_timeout_error_still_retries(self, mock_fallback):
        """Non-timeout errors should still retry normally."""
        from aido.nodes import _retry_claude_call

        responses = [
            CLIResponse(
                content="",
                model="opus",
                backend="claude-code",
                success=False,
                error="connection reset",
            ),
            CLIResponse(
                content="# Good result with enough content for validation test",
                model="opus",
                backend="claude-code",
                success=True,
            ),
        ]
        mock_fallback.side_effect = responses
        result = _retry_claude_call(
            ["opus", "sonnet"],
            "prompt",
            node_name="synthesis",
            retries=2,
            timeout_s=900,
        )
        assert result.success
        assert mock_fallback.call_count == 2


class TestRetryWrap:
    """Tests for graph-level node retry wrapper."""

    def test_returns_immediately_on_success(self):
        from aido.graphs import _retry_wrap

        call_count = 0

        def fake_node(state):
            nonlocal call_count
            call_count += 1
            return {"result": "good content"}

        wrapped = _retry_wrap(fake_node, "test_node", "result")
        result = wrapped({"research_config": {"retries": {"researcher": 2}}})
        assert result == {"result": "good content"}
        assert call_count == 1

    def test_retries_on_error_content(self):
        from aido.graphs import _retry_wrap

        call_count = 0

        def fake_node(state):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return {"result": "[Error: failed]"}
            return {"result": "good content"}

        wrapped = _retry_wrap(fake_node, "test_node", "result")
        result = wrapped({"research_config": {"retries": {"researcher": 2}}})
        assert result == {"result": "good content"}
        assert call_count == 3  # 1 initial + 2 retries

    def test_returns_last_error_when_retries_exhausted(self):
        from aido.graphs import _retry_wrap

        def fake_node(state):
            return {"result": "[Error: always fails]"}

        wrapped = _retry_wrap(fake_node, "test_node", "result")
        result = wrapped({"research_config": {"retries": {"researcher": 1}}})
        assert "Error" in result["result"]

    def test_reads_retry_count_from_config(self):
        from aido.graphs import _retry_wrap

        call_count = 0

        def fake_node(state):
            nonlocal call_count
            call_count += 1
            return {"result": ""}  # Empty = failure

        wrapped = _retry_wrap(fake_node, "test_node", "result")
        # Config says 0 retries — should only call once
        wrapped({"research_config": {"retries": {"researcher": 0}}})
        assert call_count == 1

    def test_uses_custom_retry_config_key(self):
        from aido.graphs import _retry_wrap

        call_count = 0

        def fake_node(state):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                return {"prompt": ""}
            return {"prompt": "crafted prompt text"}

        wrapped = _retry_wrap(fake_node, "test_node", "prompt", "craft_prompt")
        result = wrapped({"research_config": {"retries": {"craft_prompt": 1}}})
        assert result == {"prompt": "crafted prompt text"}
        assert call_count == 2


class TestSummarizeHistoryConfigPropagation:
    """Verify _summarize_history reads model from config."""

    @patch("aido.nodes.common._retry_claude_call")
    def test_uses_summarize_history_model_from_config(self, mock_call, test_config):
        from aido.nodes import _summarize_history

        mock_call.return_value = CLIResponse(
            content="## Key Findings\n- Finding 1\n## Gaps Filled\n- Gap 1\n## Open Questions\n- Q1",
            model="custom-history-model",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 100, "output_tokens": 50},
            duration_ms=500,
        )

        # Override the history model in config
        cfg = ResearchConfig(
            **{
                **{
                    f.name: getattr(test_config, f.name)
                    for f in test_config.__dataclass_fields__.values()
                },
                "synthesis": SynthesisConfig(
                    **{
                        **test_config.synthesis.__dict__,
                        "summarize_history_model": ["custom-history-model"],
                    },
                ),
            }
        )

        _summarize_history("prev history", "new synthesis " * 50, loop=2, cfg=cfg)

        call_args = mock_call.call_args
        models = call_args[0][0]
        assert models == ["custom-history-model"]
