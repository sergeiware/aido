"""Tests for graph structure — verify edges, routing, and compilation."""

from aido.graphs import (
    build_build_graph,
    build_fix_graph,
    build_implement_graph,
    build_review_graph,
    build_test_graph,
)
from aido.graphs_research import build_research_graph


class TestGraphCompilation:
    """Verify all graphs compile without errors."""

    def test_research_graph_compiles(self):
        graph = build_research_graph()
        assert graph is not None

    def test_review_graph_compiles(self):
        graph = build_review_graph()
        assert graph is not None

    def test_build_graph_compiles(self):
        graph = build_build_graph()
        assert graph is not None

    def test_test_graph_compiles(self):
        graph = build_test_graph()
        assert graph is not None

    def test_implement_graph_compiles(self):
        graph = build_implement_graph()
        assert graph is not None

    def test_fix_graph_compiles(self):
        graph = build_fix_graph()
        assert graph is not None


class TestResearchGraphStructure:
    """Verify research graph has expected nodes (T-10 unified round)."""

    def test_has_researcher_node(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "researcher" in node_names
        assert "commit_report" in node_names

    def test_has_read_jira_node(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "read_jira" in node_names


class TestFullResearchGraphStructure:
    """Verify research graph has expected nodes including dual-strategist."""

    def test_research_graph_compiles(self):
        graph = build_research_graph()
        assert graph is not None

    def test_has_parallel_research_nodes(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "researcher" in node_names
        assert "gemini_researcher" in node_names

    def test_has_dual_strategist_nodes(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "craft_gemini_search_prompt" in node_names
        assert "merge_search_prompts" in node_names

    def test_has_t10_round_nodes(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "critic_node" in node_names
        assert "deliberation_node" in node_names
        assert "round_synthesis_node" in node_names
        assert "convergence_node" in node_names

    def test_has_commit_node(self):
        graph = build_research_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "commit_report" in node_names


class TestReviewGraphStructure:
    """Verify review graph has expected nodes."""

    def test_has_parallel_review_nodes(self):
        graph = build_review_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "quality_review" in node_names
        assert "architecture_review" in node_names
        assert "merge_review" in node_names


class TestBuildGraphStructure:
    """Verify build graph has expected nodes."""

    def test_has_all_build_targets(self):
        graph = build_build_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "build_rust" in node_names
        assert "build_wasm" in node_names
        assert "build_web" in node_names
        assert "build_python" in node_names
        assert "build_report" in node_names


class TestTestGraphStructure:
    """Verify test graph has expected nodes."""

    def test_has_all_test_targets(self):
        graph = build_test_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "test_rust" in node_names
        assert "test_python" in node_names
        assert "test_browser" in node_names
        assert "test_report" in node_names


class TestImplementGraphStructure:
    """Verify implement graph has expected nodes and gates."""

    def test_has_core_nodes(self):
        graph = build_implement_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "create_branch" in node_names
        assert "plan" in node_names
        assert "plan_approval" in node_names
        assert "implement" in node_names
        assert "simplify" in node_names
        assert "automated_checks" in node_names
        assert "uat_approval" in node_names
        assert "create_pr" in node_names
        assert "report" in node_names

    def test_has_tdd_node(self):
        graph = build_implement_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "write_tests" in node_names

    def test_has_no_branch_nodes(self):
        graph = build_implement_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "read_jira_only" in node_names
        assert "commit_to_mvp" in node_names


class TestCheckpointer:
    """Verify graph checkpointer selection (PostgresSaver, else ephemeral MemorySaver)."""

    def test_get_checkpointer_returns_memory_saver_without_postgres(self, monkeypatch):
        # T-04: no SqliteSaver file fallback — a non-Postgres DSN → in-memory checkpointer.
        from langgraph.checkpoint.memory import MemorySaver

        from aido.graphs import _get_checkpointer

        monkeypatch.delenv("AIDO_DB_DSN", raising=False)
        cp = _get_checkpointer()
        assert isinstance(cp, MemorySaver)

    def test_checkpointer_is_singleton(self):
        from aido.graphs import _get_checkpointer

        cp1 = _get_checkpointer()
        cp2 = _get_checkpointer()
        assert cp1 is cp2

    def test_research_graph_uses_sqlite_checkpointer(self):
        graph = build_research_graph()
        # The compiled graph should have a checkpointer attribute
        assert hasattr(graph, "checkpointer")

    def test_postgres_checkpointer_uses_direct_connection(self, monkeypatch):
        """PostgresSaver must be built via psycopg.connect, not from_conn_string.

        from_conn_string is a @contextmanager — calling .setup() on it raises
        AttributeError because you get a _GeneratorContextManager, not a saver.
        """
        from unittest.mock import MagicMock, patch

        import aido.graphs as _graphs

        _graphs._checkpointer_instance = None
        monkeypatch.setenv("AIDO_DB_DSN", "postgresql+psycopg://aido@localhost/aido")

        mock_conn = MagicMock()
        mock_saver = MagicMock()

        with patch("psycopg.connect", return_value=mock_conn) as mock_connect:
            with patch("langgraph.checkpoint.postgres.PostgresSaver", return_value=mock_saver):
                from aido.graphs import _get_checkpointer

                _get_checkpointer()

                # Must use psycopg.connect, not from_conn_string
                mock_connect.assert_called_once()
                # +psycopg prefix must be stripped for psycopg compatibility
                conn_string_used = mock_connect.call_args[0][0]
                assert "+psycopg" not in conn_string_used
                assert "postgresql://" in conn_string_used
                # setup() must be called on the saver instance
                mock_saver.setup.assert_called_once()

        _graphs._checkpointer_instance = None

    def test_postgres_checkpointer_falls_back_to_memory_on_error(self, monkeypatch):
        """If the Postgres connection fails, degrade to an ephemeral MemorySaver (T-04)."""
        from langgraph.checkpoint.memory import MemorySaver

        import aido.graphs as _graphs

        _graphs._checkpointer_instance = None
        monkeypatch.setenv("AIDO_DB_DSN", "postgresql+psycopg://bad@localhost/nope")

        from unittest.mock import patch

        with patch("psycopg.connect", side_effect=Exception("connection refused")):
            from aido.graphs import _get_checkpointer

            cp = _get_checkpointer()
            assert isinstance(cp, MemorySaver)

        _graphs._checkpointer_instance = None


class TestFixGraphStructure:
    """Verify fix graph has expected nodes and gates."""

    def test_has_core_nodes(self):
        graph = build_fix_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "create_fix_branch" in node_names
        assert "claude_diagnose" in node_names
        assert "gemini_diagnose" in node_names
        assert "merge_diagnoses" in node_names
        assert "diagnosis_approval" in node_names
        assert "fix_code" in node_names
        assert "fix_simplify" in node_names
        assert "fix_checks" in node_names
        assert "verify_approval" in node_names
        assert "fix_create_pr" in node_names
        assert "fix_report" in node_names

    def test_has_parallel_diagnosis(self):
        """Verify both diagnose nodes fan out from create_fix_branch."""
        graph = build_fix_graph()
        drawable = graph.get_graph()
        # Check that create_fix_branch has edges to both diagnose nodes
        edges_from_branch = [e.target for e in drawable.edges if e.source == "create_fix_branch"]
        assert "claude_diagnose" in edges_from_branch
        assert "gemini_diagnose" in edges_from_branch

    def test_diagnosis_fan_in(self):
        """Verify both diagnose nodes converge to synthesis."""
        graph = build_fix_graph()
        drawable = graph.get_graph()
        edges_to_synthesis = [e.source for e in drawable.edges if e.target == "merge_diagnoses"]
        assert "claude_diagnose" in edges_to_synthesis
        assert "gemini_diagnose" in edges_to_synthesis
