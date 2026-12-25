"""Tests for TASK-0: citation validation wired into research graph."""

from __future__ import annotations

from unittest.mock import patch

# ---------------------------------------------------------------------------
# _commit_destination — routing helper in round_synthesis
# ---------------------------------------------------------------------------


class TestCommitDestination:
    def _state(self, enabled: bool | None = None) -> dict:
        state: dict = {}
        if enabled is not None:
            state["research_config"] = {"citation_validation": {"enabled": enabled}}
        return state

    def test_no_config_returns_commit_report(self):
        from aido.nodes.round_synthesis import _commit_destination

        # TASK-0 T-1.6: with no citation_validation, route now goes through
        # verify_and_remediate (which the node itself skips when disabled per
        # depth config / smoke mode / first run) before commit_report.
        assert _commit_destination({}) == "verify_and_remediate"

    def test_disabled_returns_verify_and_remediate(self):
        from aido.nodes.round_synthesis import _commit_destination

        assert _commit_destination(self._state(enabled=False)) == "verify_and_remediate"

    def test_enabled_returns_citation_validation(self):
        from aido.nodes.round_synthesis import _commit_destination

        assert _commit_destination(self._state(enabled=True)) == "citation_validation"

    def test_missing_citation_validation_key_returns_verify_and_remediate(self):
        from aido.nodes.round_synthesis import _commit_destination

        state = {"research_config": {"other_key": True}}
        assert _commit_destination(state) == "verify_and_remediate"

    def test_empty_research_config_returns_verify_and_remediate(self):
        from aido.nodes.round_synthesis import _commit_destination

        assert _commit_destination({"research_config": {}}) == "verify_and_remediate"


# ---------------------------------------------------------------------------
# _maybe_validate_citations — citation validation node in graphs_research
# ---------------------------------------------------------------------------


class TestMaybeValidateCitations:
    def _state_with_report(self, enabled: bool, merged_report: str = "some text") -> dict:
        return {
            "research_config": {"citation_validation": {"enabled": enabled}},
            "merged_report": merged_report,
        }

    def test_disabled_returns_no_citation_report(self):
        from aido.graphs_research import _maybe_validate_citations

        result = _maybe_validate_citations(self._state_with_report(enabled=False))
        assert "citation_report" not in result

    def test_enabled_empty_merged_report_returns_no_citation_report(self):
        from aido.graphs_research import _maybe_validate_citations

        result = _maybe_validate_citations(self._state_with_report(enabled=True, merged_report=""))
        assert "citation_report" not in result

    def test_enabled_with_text_runs_validation(self):
        from aido.graphs_research import _maybe_validate_citations

        mock_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=mock_report
        ) as mock_cv:
            result = _maybe_validate_citations(self._state_with_report(enabled=True))

        mock_cv.assert_called_once_with("some text", no_llm=False, timeout_s=600)
        assert result["citation_report"] == mock_report

    def test_validation_error_does_not_raise(self):
        """Non-blocking: validation errors should not fail the pipeline."""
        from aido.graphs_research import _maybe_validate_citations

        error_report = {"citations": [], "error": "timeout"}
        with patch("aido.graphs_research.citation_validation_node", return_value=error_report):
            result = _maybe_validate_citations(self._state_with_report(enabled=True))

        assert result["citation_report"]["error"] == "timeout"

    def test_uses_merged_report_as_primary_text(self):
        from aido.graphs_research import _maybe_validate_citations

        state = {
            "research_config": {"citation_validation": {"enabled": True}},
            "merged_report": "final merged report text",
            "researcher_draft": "earlier draft text",
        }
        with patch(
            "aido.graphs_research.citation_validation_node",
            return_value={"citations": [], "error": None},
        ) as mock_cv:
            _maybe_validate_citations(state)

        mock_cv.assert_called_once_with("final merged report text", no_llm=False, timeout_s=600)


# ---------------------------------------------------------------------------
# Graph structure — citation_validation node present and connected
# ---------------------------------------------------------------------------


class TestGraphContainsCitationValidation:
    def test_citation_validation_node_in_graph(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        assert "citation_validation" in graph.nodes

    def test_all_required_nodes_present(self):
        from aido.graphs_research import build_research_graph

        graph = build_research_graph()
        required = {
            "researcher",
            "critic_node",
            "deliberation_node",
            "round_synthesis_node",
            "convergence_node",
            "citation_validation",
            "commit_report",
        }
        missing = required - set(graph.nodes.keys())
        assert not missing, f"Missing nodes: {missing}"
