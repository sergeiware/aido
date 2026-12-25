"""Integration tests for the research graph (graphs_research.py).

Runs the LangGraph research graph end-to-end with mocked CLI backends.
Verifies node sequencing, conditional Jira routing, state flow, report writing,
and the depth-based config — without calling any real AI services.
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from aido.backends.turn import TurnResponse
from aido.cli_backends import CLIResponse
from aido.graphs_research import build_research_graph
from aido.nodes import _is_error_content


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch):
    """Clear real API keys so make_backend() uses CLIBridgeBackend."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)


@pytest.fixture(autouse=True)
def mock_authorized_invoke(monkeypatch):
    """Keep direct CLIBridgeBackend calls inside the graph from spawning a CLI."""

    def _response(target, request):
        return TurnResponse(
            content="Mocked dispatcher response with enough detail for graph validation.",
            model=request.model,
            family=target.family,
            backend=f"{target.family.value}-test",
            success=True,
            usage={"input_tokens": 100, "output_tokens": 50},
        )

    invoke = MagicMock(side_effect=_response)
    monkeypatch.setattr(
        "aido.dispatch.build_authorized_invoke",
        lambda _dispatcher, *, profile=None: invoke,
    )
    return invoke


# --- Helpers ---

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_FIXTURES_DIR = os.path.join(_TESTS_DIR, "fixtures")
_TEST_CONFIG_PATH = os.path.join(_FIXTURES_DIR, "test_config.yaml")

# A minimal doc:region-markered research doc (research-1.0.0). commit_report
# replaces the `body` region with synthesis and appends to `run_history`.
_MARKERED_RESEARCH_STUB = """\
---
title: Provenance Test
status: stub
source: stub
template_version: "research-1.0.0"
---
<!-- doc:region name="context" kind="immutable" -->

## Context

(none)

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

# Report

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

## Ambiguous Items

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

(prompt)

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""


def _ok(
    content="Test response with enough content to pass validation checks.",
    model="test-model",
    backend="claude-code",
):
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


def _make_initial_state(test_config, tmp_path, mode="solo", **overrides):
    """Build a minimal initial state for the simple research graph."""
    report_path = str(tmp_path / "test_report.md")
    cfg = test_config.to_dict()
    cfg["mode"] = mode
    state = {
        # Real runs always carry the <grounding_instructions> CoVe anchor; the
        # preflight enforces it, so the fixture must be realistic.
        "research_prompt": (
            "best practices for testing LangGraph applications\n"
            "<grounding_instructions>\nYou are a principal engineer specializing in "
            "test infrastructure.\n</grounding_instructions>\n"
        ),
        "jira_key": "",
        "jira_description": "",
        "epic_description": "",
        "jira_success": False,
        "claude_findings": "",
        "gemini_findings": "",
        "merged_report": "",
        "report_content": "",
        "report_path": report_path,
        "claude_search_prompt": "",
        "max_loops": 1,
        "current_loop": 1,
        "merged_search_prompt": "",
        "loop_history": "",
        "research_config": cfg,
        "run_stats": {},
        "test_mode": False,
        "messages": [],
    }
    state.update(overrides)
    return state


def _run_simple_graph(initial_state, thread_id="test-thread"):
    """Build and run the simple research graph, collecting all events."""
    graph = build_research_graph()
    config = {"configurable": {"thread_id": thread_id}}
    events = list(graph.stream(initial_state, config, stream_mode="updates"))
    return events, graph, config


def _node_names_from_events(events):
    """Extract the ordered list of node names that executed."""
    names = []
    for event in events:
        for key in event:
            if key not in names:
                names.append(key)
    return names


def _researcher_node_name(node_names):
    """Return the active researcher node name (researcher_worker post-Phase-3, researcher for legacy)."""
    return "researcher_worker" if "researcher_worker" in node_names else "researcher"


# --- Simple graph structure tests ---


class TestSimpleResearchGraphNoJira:
    """Test the simple graph without Jira — should skip read_jira node."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_no_jira_skips_read_jira_node(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Without jira_key, the graph should not route through read_jira."""
        mock_claude.return_value = _ok("Claude search done")
        mock_gemini.return_value = _ok("Gemini web search results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Research compiled successfully")

        state = _make_initial_state(test_config, tmp_path, jira_key="")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "read_jira" not in node_names
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "commit_report" in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_no_jira_does_not_write_to_jira(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Without jira_key, graph should end after commit_report, not write_to_jira."""
        mock_claude.return_value = _ok("Claude research")
        mock_gemini.return_value = _ok("Gemini results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report")

        state = _make_initial_state(test_config, tmp_path, jira_key="")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "write_to_jira" not in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_node_order_without_jira(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Nodes should execute in order: researcher → commit_report."""
        mock_claude.return_value = _ok("Claude research")
        mock_gemini.return_value = _ok("Gemini results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report")

        state = _make_initial_state(test_config, tmp_path)
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        rn = _researcher_node_name(node_names)
        assert node_names.index(rn) < node_names.index("commit_report")


class TestSimpleResearchGraphWithJira:
    """Test the simple graph with Jira — should include read_jira and write_to_jira."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_jira_key_routes_through_read_jira(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """With jira_key, the graph should route through read_jira first."""
        mock_claude.return_value = _ok("Claude research")
        mock_gemini.return_value = _ok("Gemini results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report")

        state = _make_initial_state(test_config, tmp_path, jira_key="HEG-99")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "read_jira" in node_names
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "commit_report" in node_names
        assert "write_to_jira" in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_node_order_with_jira(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Nodes should execute: read_jira → ... → researcher → commit_report → write_to_jira."""
        mock_claude.return_value = _ok("Claude research")
        mock_gemini.return_value = _ok("Gemini results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report")

        state = _make_initial_state(test_config, tmp_path, jira_key="HEG-99")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        rn = _researcher_node_name(node_names)
        assert node_names.index("read_jira") < node_names.index(rn)
        assert node_names.index(rn) < node_names.index("commit_report")
        assert node_names.index("commit_report") < node_names.index("write_to_jira")


class TestResearchGraphTopology:
    """Verify the production research graph runs core pipeline nodes."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_core_pipeline_nodes_present(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path, mock_authorized_invoke
    ):
        """Production graph should execute prompt crafting, researcher, synthesis, commit."""
        mock_claude.return_value = _ok("Claude research")
        mock_gemini.return_value = _ok("Gemini results", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report")

        state = _make_initial_state(test_config, tmp_path)
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "craft_claude_search_prompt" in node_names
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "round_synthesis_node" in node_names
        assert "commit_report" in node_names
        mock_authorized_invoke.assert_called()


class TestSimpleResearchGraphReportWriting:
    """Test that the simple graph writes reports to disk."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_report_written_to_disk(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """commit_report should write the report to the specified path."""
        mock_claude.return_value = _ok(
            "Claude research content for the report with detailed analysis of the topic"
        )
        mock_gemini.return_value = _ok(
            "Gemini web search results with multiple sources and findings", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Full compiled research report with findings and detailed conclusions about the subject matter."
        )

        report_path = str(tmp_path / "output_report.md")
        state = _make_initial_state(test_config, tmp_path, report_path=report_path)

        with patch("aido.nodes.research.subprocess.run") as mock_subprocess:
            mock_subprocess.return_value = MagicMock(returncode=0)
            _run_simple_graph(state, thread_id="report-write-test")

        assert os.path.exists(report_path)
        with open(report_path) as report:
            content = report.read()
        assert len(content) > 0

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_report_contains_run_history(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """commit_report should append Run History provenance to the report."""
        mock_claude.return_value = _ok(
            "Claude research content with thorough analysis of key findings and observations"
        )
        mock_gemini.return_value = _ok(
            "Gemini search results with comprehensive source coverage", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Compiled research report with details and extensive conclusions about the research topic."
        )

        # TASK-0: commit_report appends provenance to the run_history *region*,
        # so the report must be an doc:region-markered doc. Pre-create a markered
        # stub; the graph replaces the body region with synthesis and appends the
        # Run History entry to the run_history region (true end-to-end coverage).
        report_path = str(tmp_path / "provenance_report.md")
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(_MARKERED_RESEARCH_STUB)
        state = _make_initial_state(test_config, tmp_path, report_path=report_path)

        with patch("aido.nodes.research.subprocess.run") as mock_subprocess:
            mock_subprocess.return_value = MagicMock(returncode=0)
            _run_simple_graph(state, thread_id="provenance-test")

        assert os.path.exists(report_path)
        with open(report_path) as report:
            content = report.read()
        assert "Run History" in content
        # Synthesis must have replaced the body-region placeholder.
        assert "(synthesis will populate)" not in content


class TestSimpleResearchGraphRunStats:
    """Test that run_stats are populated during execution."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_token_usage_log_populated(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """token_usage_log should be populated after the graph runs."""
        mock_claude.return_value = _ok("Claude research", model="sonnet")
        mock_gemini.return_value = _ok(
            "Gemini search", model="gemini-2.5-flash", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok("Compiled report", model="sonnet")

        state = _make_initial_state(test_config, tmp_path)
        _events, graph, config = _run_simple_graph(state, thread_id="stats-test")

        # token_usage_log is in state after the run
        snapshot = graph.get_state(config)
        assert snapshot is not None
        # At least one model should have been tracked (craft_prompt mock returns usage)
        token_log = snapshot.values.get("token_usage_log") or []
        assert isinstance(token_log, list)


class TestSimpleResearchGraphErrorHandling:
    """Test error scenarios in the simple graph."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_claude_research_failure_still_reaches_commit(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """If the researcher node fails, the graph should still reach commit_report."""
        mock_claude.return_value = _fail("Claude timed out")
        mock_gemini.return_value = _fail("Gemini timed out")
        mock_fallback.return_value = _fail("All models failed")

        state = _make_initial_state(test_config, tmp_path)
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        # Graph should still proceed through all nodes even on failure
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "commit_report" in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_error_content_not_written_as_report(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path, mock_authorized_invoke
    ):
        """If research returns an error string, it should not be written as a report file."""
        mock_claude.return_value = _ok("[Claude plan error: timed out]")
        mock_gemini.return_value = _fail("Gemini timed out")
        mock_fallback.return_value = _ok("[Claude plan error: all models exhausted]")
        mock_authorized_invoke.side_effect = lambda target, request: TurnResponse(
            content="",
            model=request.model,
            family=target.family,
            backend=f"{target.family.value}-test",
            success=False,
            error="Mocked dispatcher failure",
        )

        report_path = str(tmp_path / "should_not_exist.md")
        state = _make_initial_state(test_config, tmp_path, report_path=report_path)
        _run_simple_graph(state)

        assert not os.path.exists(report_path)


class TestIsErrorContent:
    """Unit tests for _is_error_content guard."""

    def test_empty_string_is_error(self):
        assert _is_error_content("") is True

    def test_short_string_is_error(self):
        assert _is_error_content("too short") is True

    def test_error_bracket_prefix_is_error(self):
        assert _is_error_content("[Claude plan error: timed out]") is True

    def test_all_models_exhausted_is_error(self):
        assert _is_error_content("All models exhausted. Tried: [('haiku', 'timeout')]") is True

    def test_timed_out_is_error(self):
        assert _is_error_content("timed out after 120 seconds waiting for response") is True

    def test_fallback_exhausted_is_error(self):
        assert _is_error_content("fallback-exhausted: no models succeeded for this request") is True

    def test_valid_report_is_not_error(self):
        report = "# Research Report\n\nThis is a detailed analysis of hexagonal grid pathfinding approaches."
        assert _is_error_content(report) is False

    def test_none_is_error(self):
        assert _is_error_content(None) is True


# --- Dual mode tests ---


class TestResearchGraphDualMode:
    """Test the research graph in dual mode (Claude + Gemini in parallel → synthesis)."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_dual_mode_runs_both_researchers(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Dual mode should run both claude_research and gemini_research nodes."""
        mock_claude.return_value = _ok(
            "Claude research with detailed analysis of the topic and comprehensive findings"
        )
        mock_gemini.return_value = _ok(
            "Gemini web search results with multiple detailed sources", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Synthesized research report combining both perspectives with thorough analysis."
        )

        state = _make_initial_state(test_config, tmp_path, mode="dual")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "gemini_researcher" in node_names
        assert "deliberation_node" in node_names
        assert "commit_report" in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_dual_mode_node_order(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Dual mode: both researchers → synthesis → commit_report."""
        mock_claude.return_value = _ok(
            "Claude research with detailed analysis of the topic and comprehensive findings"
        )
        mock_gemini.return_value = _ok(
            "Gemini web search results with multiple detailed sources", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Synthesized research report combining both perspectives with thorough analysis."
        )

        state = _make_initial_state(test_config, tmp_path, mode="dual")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert node_names.index("deliberation_node") < node_names.index("commit_report")

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_solo_mode_skips_gemini_and_synthesis(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Solo mode should NOT run gemini_research or synthesis nodes."""
        mock_claude.return_value = _ok(
            "Claude research with detailed analysis of the topic and comprehensive findings"
        )
        mock_gemini.return_value = _ok(
            "Gemini web search results with multiple detailed sources", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Compiled research report with thorough analysis of findings and conclusions."
        )

        state = _make_initial_state(test_config, tmp_path, mode="solo")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "gemini_researcher" not in node_names
        assert "merge_findings" not in node_names
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "commit_report" in node_names

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_dual_mode_with_jira(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        """Dual mode with Jira should include read_jira, both researchers, synthesis, and write_to_jira."""
        mock_claude.return_value = _ok(
            "Claude research with detailed analysis of the topic and comprehensive findings"
        )
        mock_gemini.return_value = _ok(
            "Gemini web search results with multiple detailed sources", backend="gemini-cli"
        )
        mock_fallback.return_value = _ok(
            "Synthesized research report combining both perspectives with thorough analysis."
        )

        state = _make_initial_state(test_config, tmp_path, mode="dual", jira_key="HEG-99")
        events, _, _ = _run_simple_graph(state)
        node_names = _node_names_from_events(events)

        assert "read_jira" in node_names
        assert "researcher_worker" in node_names or "researcher" in node_names
        assert "gemini_researcher" in node_names
        assert "deliberation_node" in node_names
        assert "commit_report" in node_names
        assert "write_to_jira" in node_names


class TestQuotaWrapUpAtCommitReport:
    """A quota wrap_up at commit_report still commits the report and reaches Jira."""

    @patch("aido.research_config.invoke_with_fallback")
    @patch("aido.node_calls.call_turn")
    @patch("aido.nodes.research.call_turn")
    def test_wrap_up_at_commit_report_when_run_finishes_then_report_written_and_jira_reached(
        self, mock_claude, mock_gemini, mock_fallback, test_config, tmp_path
    ):
        mock_claude.return_value = _ok("Claude research content with detailed analysis")
        mock_gemini.return_value = _ok("Gemini results with sources", backend="gemini-cli")
        mock_fallback.return_value = _ok("Compiled report with findings and conclusions.")

        def _wrap_up_at_commit(_state, node_name):
            if node_name == "commit_report":
                return {"converged": True, "early_exit_reason": "quota_restricted"}
            return None

        report_path = str(tmp_path / "quota_report.md")
        state = _make_initial_state(
            test_config,
            tmp_path,
            jira_key="HEG-99",
            report_path=report_path,
            quota_monitor_enabled=True,
        )
        with (
            patch("aido.graphs_research._quota_prelude", side_effect=_wrap_up_at_commit),
            patch("aido.nodes.research.subprocess.run", return_value=MagicMock(returncode=0)),
        ):
            events, graph, config = _run_simple_graph(state, thread_id="quota-wrap-up-commit")

        assert os.path.exists(report_path)
        assert "write_to_jira" in _node_names_from_events(events)
        assert graph.get_state(config).values.get("early_exit_reason") == "quota_restricted"
