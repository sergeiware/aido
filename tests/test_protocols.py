"""Tests for Protocol contracts, BaseState hierarchy, and factory functions."""

from aido.protocols import CLIResponseLike
from aido.state import BaseState, JiraState


class TestProtocolConformance:
    """Verify that existing classes satisfy protocol contracts."""

    def test_cli_response_satisfies_protocol(self):
        from aido.cli_backends import CLIResponse

        response = CLIResponse(content="test", model="sonnet", backend="claude-code", success=True)
        assert isinstance(response, CLIResponseLike)

    def test_node_functions_satisfy_protocol(self):
        """Spot-check that node functions are callable (NodeFunc compatible)."""
        from aido.nodes.build import build_rust_node
        from aido.nodes.research import read_jira_for_research_node

        assert callable(read_jira_for_research_node)
        assert callable(build_rust_node)

    def test_base_state_fields(self):
        """BaseState has messages field."""
        assert "messages" in BaseState.__annotations__

    def test_jira_state_inherits_base(self):
        """JiraState inherits from BaseState and adds jira_key."""
        assert "jira_key" in JiraState.__annotations__
        # messages inherited from BaseState
        all_keys = _all_annotation_keys(JiraState)
        assert "messages" in all_keys

    def test_research_state_inherits_jira(self):
        """ResearchState inherits JiraState fields."""
        from aido.state import ResearchState

        all_keys = _all_annotation_keys(ResearchState)
        assert "messages" in all_keys
        assert "jira_key" in all_keys
        assert "research_prompt" in all_keys

    def test_review_state_inherits_jira(self):
        """ReviewState inherits JiraState fields."""
        from aido.state import ReviewState

        all_keys = _all_annotation_keys(ReviewState)
        assert "messages" in all_keys
        assert "jira_key" in all_keys
        assert "focus" in all_keys

    def test_test_state_inherits_jira(self):
        """TestState inherits JiraState fields."""
        from aido.state import TestState

        all_keys = _all_annotation_keys(TestState)
        assert "messages" in all_keys
        assert "jira_key" in all_keys

    def test_fix_state_inherits_jira(self):
        """FixState inherits JiraState fields."""
        from aido.state import FixState

        all_keys = _all_annotation_keys(FixState)
        assert "messages" in all_keys
        assert "jira_key" in all_keys
        assert "bug_description" in all_keys

    def test_implement_state_inherits_jira(self):
        """ImplementState inherits JiraState fields."""
        from aido.state import ImplementState

        all_keys = _all_annotation_keys(ImplementState)
        assert "messages" in all_keys
        assert "jira_key" in all_keys
        assert "spec" in all_keys

    def test_build_state_inherits_base_not_jira(self):
        """BuildState inherits BaseState (no jira_key)."""
        from aido.state import BuildState

        all_keys = _all_annotation_keys(BuildState)
        assert "messages" in all_keys
        assert "jira_key" not in all_keys


class TestFactories:
    """Test factory function creation (not execution -- no CLI needed)."""

    def test_create_claude_caller_returns_callable(self):
        from aido.shared.factories import create_claude_caller

        caller = create_claude_caller(["sonnet"], "test_node", retries=1)
        assert callable(caller)

    def test_create_gemini_caller_returns_callable(self):
        from aido.shared.factories import create_gemini_caller

        caller = create_gemini_caller(["gemini-3-flash-low"], "test_node")
        assert callable(caller)


def _all_annotation_keys(cls: type) -> set[str]:
    """Collect annotation keys from a TypedDict and all its bases."""
    keys: set[str] = set()
    for klass in cls.__mro__:
        if hasattr(klass, "__annotations__"):
            keys.update(klass.__annotations__.keys())
    return keys
