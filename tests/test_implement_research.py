"""Tests for research node in the implement graph."""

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


def _authorized_response() -> MagicMock:
    def response(target, request):
        from aido.backends.turn import TurnResponse

        return TurnResponse(
            content="model output",
            model=request.model,
            family=target.family,
            backend="test",
            success=True,
        )

    return MagicMock(side_effect=response)


class TestImplementResearchNode:
    """Unit tests for implement_research_node."""

    @patch("aido.node_calls.call_turn")
    def test_returns_findings_on_success(self, mock_gemini):
        from aido.nodes import implement_research_node

        mock_gemini.return_value = _ok("Use trait-based registry pattern for extensibility")
        state = {
            "spec": "Resource Registry",
            "jira_description": "Implement 8 string-keyed resources",
        }

        result = implement_research_node(state)

        assert result["research_findings"] == "Use trait-based registry pattern for extensibility"
        assert mock_gemini.called
        # Verify query includes spec and jira context
        call_args = mock_gemini.call_args
        prompt = call_args[0][1]
        assert "Resource Registry" in prompt
        assert "string-keyed resources" in prompt

    @patch("aido.cli_backends.invoke_interactions_api", return_value=_fail("api also failed"))
    @patch("aido.node_calls.call_turn")
    def test_graceful_on_failure(self, mock_gemini, mock_api):
        from aido.nodes import implement_research_node

        mock_gemini.return_value = _fail("timeout")
        state = {"spec": "Resource Registry", "jira_description": ""}

        result = implement_research_node(state)

        assert result["research_findings"] == ""

    @patch("aido.node_calls.call_turn")
    def test_works_without_jira_description(self, mock_gemini):
        from aido.nodes import implement_research_node

        mock_gemini.return_value = _ok("findings about logging best practices and patterns")
        state = {"spec": "Add logging", "jira_description": ""}

        result = implement_research_node(state)

        assert result["research_findings"] == "findings about logging best practices and patterns"
        prompt = mock_gemini.call_args[0][1]
        assert "Add logging" in prompt

    @patch("aido.node_calls.call_turn")
    def test_truncates_long_jira_description(self, mock_gemini):
        from aido.nodes import implement_research_node

        mock_gemini.return_value = _ok("findings about feature implementation details")
        long_desc = "x" * 5000
        state = {"spec": "Feature", "jira_description": long_desc}

        implement_research_node(state)

        prompt = mock_gemini.call_args[0][1]
        # Jira description should be truncated to 2000 chars
        assert len(prompt) < 5000


class TestPlanNodeUsesResearch:
    """Verify plan_node includes research_findings in its prompt."""

    @patch("aido.node_calls.call_turn")
    def test_plan_includes_research_findings(self, mock_gemini):
        from aido.nodes import plan_node

        mock_gemini.return_value = _ok("Implementation plan here")
        state = {
            "spec": "Resource Registry",
            "jira_description": "",
            "plan_feedback": "",
            "research_findings": "Use HashMap<String, T> pattern for registries",
        }

        plan_node(state)

        prompt = mock_gemini.call_args[0][1]
        assert "HashMap<String, T>" in prompt

    @patch("aido.node_calls.call_turn")
    def test_plan_works_without_research_findings(self, mock_gemini):
        from aido.nodes import plan_node

        mock_gemini.return_value = _ok("Implementation plan here")
        state = {
            "spec": "Resource Registry",
            "jira_description": "",
            "plan_feedback": "",
            "research_findings": "",
        }

        result = plan_node(state)

        assert result["plan"] == "Implementation plan here"


class TestImplementGraphResearchRouting:
    """Integration tests for research node routing in implement graph."""

    @patch("aido.nodes.implement._run_shell", return_value="")
    @patch("aido.dispatch.build_authorized_invoke")
    def test_graph_includes_research_node(self, mock_build_invoke, _mock_shell):
        """Dev flow includes research between create_branch and plan."""
        from aido.graphs import build_implement_graph

        mock_build_invoke.return_value = _authorized_response()

        graph = build_implement_graph()
        config = {"configurable": {"thread_id": "test-impl-research"}}

        events = []
        for chunk in graph.stream(
            {
                "spec": "Test feature",
                "jira_key": "",
                "no_branch": False,
                "skip_research": False,
                "messages": [],
            },
            config=config,
            stream_mode="updates",
        ):
            events.extend(chunk)

        # Research should appear between create_branch and plan
        assert "research" in events
        branch_idx = events.index("create_branch")
        research_idx = events.index("research")
        plan_idx = events.index("plan")
        assert branch_idx < research_idx < plan_idx

    @patch("aido.nodes.implement._run_shell", return_value="")
    @patch("aido.dispatch.build_authorized_invoke")
    def test_graph_skips_research_when_flagged(self, mock_build_invoke, _mock_shell):
        """skip_research=True bypasses research node."""
        from aido.graphs import build_implement_graph

        mock_build_invoke.return_value = _authorized_response()

        graph = build_implement_graph()
        config = {"configurable": {"thread_id": "test-impl-skip"}}

        events = []
        for chunk in graph.stream(
            {
                "spec": "Test feature",
                "jira_key": "",
                "no_branch": False,
                "skip_research": True,
                "messages": [],
            },
            config=config,
            stream_mode="updates",
        ):
            events.extend(chunk)

        assert "research" not in events

    @patch("aido.nodes.implement._run_shell", return_value="")
    @patch("aido.dispatch.build_authorized_invoke")
    def test_no_branch_flow_includes_research(self, mock_build_invoke, _mock_shell):
        """No-branch flow also includes research between read_jira_only and plan."""
        from aido.graphs import build_implement_graph

        mock_build_invoke.return_value = _authorized_response()

        graph = build_implement_graph()
        config = {"configurable": {"thread_id": "test-impl-nobranch"}}

        events = []
        for chunk in graph.stream(
            {
                "spec": "Update docs",
                "jira_key": "",
                "no_branch": True,
                "skip_research": False,
                "messages": [],
            },
            config=config,
            stream_mode="updates",
        ):
            events.extend(chunk)

        assert "research" in events
        jira_idx = events.index("read_jira_only")
        research_idx = events.index("research")
        plan_idx = events.index("plan")
        assert jira_idx < research_idx < plan_idx
