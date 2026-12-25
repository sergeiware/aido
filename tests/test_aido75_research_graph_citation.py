"""Tests for TASK-0: citation validation integration in research graph."""

from __future__ import annotations

from unittest.mock import patch


class TestMaybeValidateCitations:
    """Tests for _maybe_validate_citations in graphs_research."""

    def _state(self, **overrides):
        base = {
            "research_config": {
                "citation_validation": {
                    "enabled": True,
                    "streaming": False,
                    "timeout_s": 120,
                }
            },
            "merged_report": "See arXiv:2301.00001 for details.",
        }
        base.update(overrides)
        return base

    def test_skips_when_disabled(self):
        from aido.graphs_research import _maybe_validate_citations

        state = self._state()
        state["research_config"]["citation_validation"]["enabled"] = False
        result = _maybe_validate_citations(state)
        assert result == {}

    def test_skips_when_no_merged_report(self):
        from aido.graphs_research import _maybe_validate_citations

        state = self._state(merged_report="")
        result = _maybe_validate_citations(state)
        assert result == {}

    def test_runs_validation_when_enabled(self):
        from aido.graphs_research import _maybe_validate_citations

        fake_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            result = _maybe_validate_citations(self._state())
        mock_cv.assert_called_once()
        assert result == {"citation_report": fake_report}

    def test_passes_no_llm_from_config(self):
        from aido.graphs_research import _maybe_validate_citations

        state = self._state()
        state["research_config"]["citation_validation"]["no_llm"] = True
        fake_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            _maybe_validate_citations(state)
        _, kwargs = mock_cv.call_args
        assert kwargs.get("no_llm") is True

    def test_passes_timeout_from_config(self):
        from aido.graphs_research import _maybe_validate_citations

        state = self._state()
        state["research_config"]["citation_validation"]["timeout_s"] = 900
        fake_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            _maybe_validate_citations(state)
        _, kwargs = mock_cv.call_args
        assert kwargs.get("timeout_s") == 900

    def test_default_no_llm_is_false(self):
        from aido.graphs_research import _maybe_validate_citations

        fake_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            _maybe_validate_citations(self._state())
        _, kwargs = mock_cv.call_args
        assert kwargs.get("no_llm") is False

    def test_default_timeout_is_600(self):
        from aido.graphs_research import _maybe_validate_citations

        state = self._state()
        del state["research_config"]["citation_validation"]["timeout_s"]
        fake_report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_research.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            _maybe_validate_citations(state)
        _, kwargs = mock_cv.call_args
        assert kwargs.get("timeout_s") == 600

    def test_skips_when_citation_validation_key_missing(self):
        from aido.graphs_research import _maybe_validate_citations

        state = {"research_config": {}, "merged_report": "arXiv:2301.00001"}
        result = _maybe_validate_citations(state)
        assert result == {}


class TestCitationValidationNodeTimeout:
    """Test timeout_s is passed through to subprocess."""

    def test_timeout_passed_to_subprocess(self):
        from unittest.mock import MagicMock

        from aido.research.nodes.citation import citation_validation_node

        captured_kwargs = {}

        def fake_run(cmd, **kwargs):
            captured_kwargs.update(kwargs)
            r = MagicMock()
            r.returncode = 0
            r.stderr = ""
            r.stdout = ""
            return r

        with (
            patch("aido.research.nodes.citation.subprocess.run", side_effect=fake_run),
            patch("aido.research.nodes.citation.shutil.rmtree"),
        ):
            citation_validation_node("text", timeout_s=900)

        assert captured_kwargs.get("timeout") == 900

    def test_default_timeout_is_300(self):
        from unittest.mock import MagicMock

        from aido.research.nodes.citation import citation_validation_node

        captured_kwargs = {}

        def fake_run(cmd, **kwargs):
            captured_kwargs.update(kwargs)
            r = MagicMock()
            r.returncode = 0
            r.stderr = ""
            r.stdout = ""
            return r

        with (
            patch("aido.research.nodes.citation.subprocess.run", side_effect=fake_run),
            patch("aido.research.nodes.citation.shutil.rmtree"),
        ):
            citation_validation_node("text")

        assert captured_kwargs.get("timeout") == 300
