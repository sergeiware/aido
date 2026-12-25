"""Tests for research node in the fix graph."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aido.cli_backends import CLIResponse


def _ok(
    content="research findings with enough detail for validation",
    model="gemini-3.1-pro-low",
    backend="gemini-cli",
):
    return CLIResponse(
        content=content,
        model=model,
        backend=backend,
        success=True,
        usage={"input_tokens": 100, "output_tokens": 200},
        duration_ms=500,
    )


def _fail(error="test error"):
    return CLIResponse(
        content="",
        model="test-model",
        backend="test",
        success=False,
        error=error,
    )


class TestFixResearchNode:
    """Unit tests for fix_research_node."""

    @patch("aido.node_calls.call_turn")
    def test_returns_findings_on_success(self, mock_call):
        from aido.nodes import fix_research_node

        mock_call.return_value = _ok("Known issue: race condition in async handler")
        state = {
            "bug_description": "App crashes on concurrent requests",
            "jira_description": "Timeout errors under load",
        }

        result = fix_research_node(state)

        assert result["research_findings"] == "Known issue: race condition in async handler"
        prompt = mock_call.call_args[0][1]
        assert "concurrent requests" in prompt
        assert "Timeout errors" in prompt

    @patch("aido.cli_backends.invoke_interactions_api", return_value=_fail("api also failed"))
    @patch("aido.node_calls.call_turn")
    def test_graceful_on_failure(self, mock_call, mock_api):
        from aido.nodes import fix_research_node

        mock_call.return_value = _fail("quota exceeded")
        state = {"bug_description": "Bug", "jira_description": ""}

        result = fix_research_node(state)

        assert result["research_findings"] == ""

    @patch("aido.node_calls.call_turn")
    def test_works_without_jira_description(self, mock_call):
        from aido.nodes import fix_research_node

        mock_call.return_value = _ok("findings about memory leak patterns and mitigations")
        state = {"bug_description": "Memory leak", "jira_description": ""}

        result = fix_research_node(state)

        assert result["research_findings"] == "findings about memory leak patterns and mitigations"


class TestDiagnosisSynthesisIncludesResearch:
    """Verify merge_diagnoses_node includes research_findings."""

    @patch("aido.nodes.fix.call_turn")
    def test_synthesis_includes_research(self, mock_call):
        from aido.nodes import merge_diagnoses_node

        mock_call.return_value = _ok("unified diagnosis", model="sonnet", backend="claude-code")
        state = {
            "claude_diagnosis": "Root cause: null pointer",
            "gemini_diagnosis": "Similar to upstream issue #123",
            "research_findings": "Known bug in v2.1 — fixed in v2.2 by adding null check",
        }

        merge_diagnoses_node(state)

        prompt = mock_call.call_args[0][1]
        assert "Known bug in v2.1" in prompt

    @patch("aido.nodes.fix.call_turn")
    def test_synthesis_works_without_research(self, mock_call):
        from aido.nodes import merge_diagnoses_node

        mock_call.return_value = _ok("unified diagnosis", model="sonnet", backend="claude-code")
        state = {
            "claude_diagnosis": "Root cause: null pointer",
            "gemini_diagnosis": "Similar pattern found",
            "research_findings": "",
        }

        result = merge_diagnoses_node(state)

        assert result["diagnosis"] == "unified diagnosis"


class TestFixGraphResearchRouting:
    """Integration tests for research node in fix graph."""

    @patch("aido.nodes.fix._run_shell", return_value="")
    @patch("aido.dispatch.build_authorized_invoke")
    def test_fix_graph_runs_research_in_parallel(self, mock_build_invoke, _mock_shell):
        """Research runs in parallel with claude_diagnose + gemini_diagnose."""
        from aido.graphs import build_fix_graph

        def response(target, request):
            from aido.backends.turn import TurnResponse

            return TurnResponse(
                content="model output",
                model=request.model,
                family=target.family,
                backend="test",
                success=True,
            )

        mock_build_invoke.return_value = MagicMock(side_effect=response)

        graph = build_fix_graph()
        config = {"configurable": {"thread_id": "test-fix-research"}}

        events = []
        for chunk in graph.stream(
            {
                "bug_description": "Test bug",
                "jira_key": "",
                "messages": [],
            },
            config=config,
            stream_mode="updates",
        ):
            events.extend(chunk)

        # All three should appear after create_fix_branch and before merge_diagnoses
        assert "fix_research" in events
        assert "claude_diagnose" in events
        assert "gemini_diagnose" in events

        branch_idx = events.index("create_fix_branch")
        synthesis_idx = events.index("merge_diagnoses")
        research_idx = events.index("fix_research")

        assert branch_idx < research_idx < synthesis_idx
