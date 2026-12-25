"""Tests for TASK-0 critic routing — orthogonal perspectives/heterogeneous flags."""

from aido.graphs_research import (
    _resolve_critic_flags,
    build_research_graph,
)

# ---------------------------------------------------------------------------
# _resolve_critic_flags — new orthogonal flags and legacy critic_mode mapping
# ---------------------------------------------------------------------------


class TestResolveCriticFlags:
    def test_new_flags_perspectives_only(self):
        assert _resolve_critic_flags({"perspectives": True, "heterogeneous": False}) == (
            True,
            False,
        )

    def test_new_flags_heterogeneous_only(self):
        assert _resolve_critic_flags({"perspectives": False, "heterogeneous": True}) == (
            False,
            True,
        )

    def test_new_flags_both(self):
        assert _resolve_critic_flags({"perspectives": True, "heterogeneous": True}) == (True, True)

    def test_new_flags_neither(self):
        assert _resolve_critic_flags({"perspectives": False, "heterogeneous": False}) == (
            False,
            False,
        )

    def test_empty_config_defaults_perspectives_on(self):
        assert _resolve_critic_flags({}) == (True, False)

    # Legacy critic_mode backward compat
    def test_legacy_stage2_maps_to_perspectives_only(self):
        assert _resolve_critic_flags({"critic_mode": "stage2"}) == (True, False)

    def test_legacy_adversarial_maps_to_heterogeneous_only(self):
        assert _resolve_critic_flags({"critic_mode": "adversarial"}) == (False, True)

    def test_legacy_both_maps_to_both(self):
        assert _resolve_critic_flags({"critic_mode": "both"}) == (True, True)

    def test_legacy_disabled_maps_to_neither(self):
        assert _resolve_critic_flags({"critic_mode": "disabled"}) == (False, False)

    def test_new_flags_take_precedence_over_critic_mode(self):
        # If new keys are present, critic_mode is ignored
        cfg = {"critic_mode": "disabled", "perspectives": True, "heterogeneous": False}
        assert _resolve_critic_flags(cfg) == (True, False)


# ---------------------------------------------------------------------------
# Graph structure — T-10 nodes
# ---------------------------------------------------------------------------


class TestGraphStructureT10:
    def test_researcher_node_in_graph(self):
        graph = build_research_graph()
        assert "researcher" in graph.nodes

    def test_all_t10_nodes_present(self):
        graph = build_research_graph()
        nodes = set(graph.nodes.keys())
        assert {
            "researcher",
            "critic_node",
            "deliberation_node",
            "round_synthesis_node",
            "convergence_node",
        }.issubset(nodes)
