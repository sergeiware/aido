"""Integration smoke tests for TASK-0/T-10 graph wiring."""

from unittest.mock import patch

from aido.graphs_research import build_research_graph

# ---------------------------------------------------------------------------
# build_research_graph — smoke test
# ---------------------------------------------------------------------------


class TestBuildResearchGraph:
    def test_graph_compiles_without_api_key(self):
        """Graph should compile even when ANTHROPIC_API_KEY is absent."""
        import os

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            graph = build_research_graph()
        assert graph is not None

    def test_graph_contains_critic_node(self):
        graph = build_research_graph()
        node_names = set(graph.nodes.keys())
        assert "critic_node" in node_names

    def test_graph_contains_deliberation_node(self):
        graph = build_research_graph()
        node_names = set(graph.nodes.keys())
        assert "deliberation_node" in node_names

    def test_t10_nodes_present(self):
        graph = build_research_graph()
        node_names = set(graph.nodes.keys())
        expected = {
            "researcher",
            "critic_node",
            "deliberation_node",
            "round_synthesis_node",
            "convergence_node",
            "commit_report",
        }
        missing = expected - node_names
        assert not missing, f"Missing T-10 nodes: {missing}"
