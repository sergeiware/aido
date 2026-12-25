"""Tests for citation_validation_node and citation_resolution_node (TASK-0 T-26/T-27)."""

from __future__ import annotations

import textwrap
from unittest.mock import MagicMock, mock_open, patch

import pytest

from aido.research.nodes.citation import (
    CitationValidationError,
    _map_verdict,
    citation_resolution_node,
    citation_validation_node,
)

# ---------------------------------------------------------------------------
# T-26: citation_validation_node
# ---------------------------------------------------------------------------


class TestMapVerdict:
    def test_pass_verdict(self):
        assert _map_verdict("PASS", "") == "PASS"

    def test_warn_maps_to_pass(self):
        assert _map_verdict("WARN", "") == "PASS"

    def test_existence_only_maps_to_pass(self):
        assert _map_verdict("EXISTENCE_ONLY", "") == "PASS"

    def test_fail_verdict(self):
        assert _map_verdict("FAIL", "") == "FAIL"

    def test_dead_maps_to_fail(self):
        assert _map_verdict("DEAD", "") == "FAIL"

    def test_contradiction_nli_overrides_pass(self):
        assert _map_verdict("PASS", "CONTRADICTION") == "NLI"

    def test_contradiction_nli_overrides_fail(self):
        assert _map_verdict("FAIL", "CONTRADICTION") == "NLI"

    def test_entailment_does_not_override(self):
        assert _map_verdict("PASS", "ENTAILMENT") == "PASS"

    def test_neutral_does_not_override(self):
        assert _map_verdict("PASS", "NEUTRAL") == "PASS"


class TestCitationValidationNode:
    def _make_json_report(self, citations: list[dict]) -> dict:
        return {"docs": [{"citations": citations}]}

    @patch("aido.research.nodes.citation.subprocess.run")
    @patch("aido.research.nodes.citation.tempfile.mkdtemp")
    @patch("aido.research.nodes.citation.os.listdir")
    @patch("aido.research.nodes.citation.os.path.exists")
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_pass_citation(
        self, mock_unlink, mock_rmtree, mock_exists, mock_listdir, mock_mkdtemp, mock_run
    ):
        mock_mkdtemp.return_value = "/tmp/out"
        mock_run.return_value = MagicMock(returncode=0, stderr="", stdout="")
        mock_exists.return_value = True
        mock_listdir.return_value = ["validation-report_test.json"]

        citations = [{"id": "2101.00001", "verdict": "PASS", "nli_label": "", "notes": []}]
        raw = self._make_json_report(citations)

        with patch("builtins.open", mock_open()):
            with patch("aido.research.nodes.citation.json.load", return_value=raw):
                report = citation_validation_node("some text with a citation")

        assert report["error"] is None
        assert len(report["citations"]) == 1
        assert report["citations"][0]["status"] == "PASS"
        assert report["citations"][0]["ref"] == "2101.00001"

    def test_script_not_found_raises(self):
        # TASK-0: an infrastructure failure (missing validator script) must fail
        # loud, not return an empty "0 citations" report that reads as success.
        with (
            patch(
                "aido.research.nodes.citation.subprocess.run",
                return_value=MagicMock(
                    returncode=1, stderr="No module named aido.citation_validator.cli"
                ),
            ),
            pytest.raises(CitationValidationError, match="No module named"),
        ):
            citation_validation_node("text")

    @patch("aido.research.nodes.citation.subprocess.run")
    @patch("aido.research.nodes.citation.tempfile.mkdtemp")
    @patch("aido.research.nodes.citation.os.path.exists", return_value=False)
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_no_json_output_and_script_error_raises(
        self, mock_unlink, mock_rmtree, mock_exists, mock_mkdtemp, mock_run
    ):
        # Validator crashed (returncode!=0, no report) → fail loud.
        mock_mkdtemp.return_value = "/tmp/out"
        mock_run.return_value = MagicMock(returncode=1, stderr="script crashed", stdout="")
        with pytest.raises(CitationValidationError, match="script crashed"):
            citation_validation_node("text")

    @patch("aido.research.nodes.citation.subprocess.run")
    @patch("aido.research.nodes.citation.tempfile.mkdtemp", return_value="/tmp/out")
    @patch("aido.research.nodes.citation.os.path.exists", return_value=False)
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_missing_deps_crash_points_to_doctor(
        self, mock_unlink, mock_rmtree, mock_exists, mock_mkdtemp, mock_run
    ):
        # The exact bug TASK-0 fixes: arxiv import crash must surface a doctor hint.
        mock_run.return_value = MagicMock(
            returncode=1, stderr="ModuleNotFoundError: No module named 'arxiv'", stdout=""
        )
        with pytest.raises(CitationValidationError, match="aido doctor --fix"):
            citation_validation_node("text")

    @patch(
        "aido.research.nodes.citation.subprocess.run", side_effect=Exception("connection timeout")
    )
    @patch("aido.research.nodes.citation.tempfile.mkdtemp", return_value="/tmp/out")
    @patch("aido.research.nodes.citation.os.path.exists", return_value=False)
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_exception_during_run_raises(
        self, mock_unlink, mock_rmtree, mock_exists, mock_mkdtemp, mock_run
    ):
        # An unexpected subprocess exception is an infra failure → fail loud.
        with pytest.raises(CitationValidationError, match="connection timeout"):
            citation_validation_node("text")

    @patch("aido.research.nodes.citation.subprocess.run")
    @patch("aido.research.nodes.citation.tempfile.mkdtemp")
    @patch("aido.research.nodes.citation.os.listdir")
    @patch("aido.research.nodes.citation.os.path.exists")
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_zero_citations_returns_empty_list(
        self, mock_unlink, mock_rmtree, mock_exists, mock_listdir, mock_mkdtemp, mock_run
    ):
        mock_mkdtemp.return_value = "/tmp/out"
        mock_run.return_value = MagicMock(returncode=0, stderr="", stdout="")
        mock_exists.return_value = True
        mock_listdir.return_value = ["validation-report_test.json"]
        empty_report = {"docs": [{"citations": []}]}

        with patch("builtins.open", mock_open()):
            with patch("aido.research.nodes.citation.json.load", return_value=empty_report):
                report = citation_validation_node("text with no citations")

        assert report["error"] is None
        assert report["citations"] == []

    @patch("aido.research.nodes.citation.subprocess.run")
    @patch("aido.research.nodes.citation.tempfile.mkdtemp")
    @patch("aido.research.nodes.citation.os.listdir")
    @patch("aido.research.nodes.citation.os.path.exists")
    @patch("aido.research.nodes.citation.shutil.rmtree")
    @patch("aido.research.nodes.citation.os.unlink")
    def test_nli_contradiction_maps_correctly(
        self, mock_unlink, mock_rmtree, mock_exists, mock_listdir, mock_mkdtemp, mock_run
    ):
        mock_mkdtemp.return_value = "/tmp/out"
        mock_run.return_value = MagicMock(returncode=0, stderr="", stdout="")
        mock_exists.return_value = True
        mock_listdir.return_value = ["validation-report_test.json"]
        citations = [
            {
                "id": "doi:10.1000/xyz",
                "verdict": "PASS",
                "nli_label": "CONTRADICTION",
                "notes": ["NLI contradiction"],
            }
        ]
        raw = {"docs": [{"citations": citations}]}

        with patch("builtins.open", mock_open()):
            with patch("aido.research.nodes.citation.json.load", return_value=raw):
                report = citation_validation_node("text")

        assert report["citations"][0]["status"] == "NLI"
        assert "NLI contradiction" in report["citations"][0]["note"]


# ---------------------------------------------------------------------------
# T-27: citation_resolution_node
# ---------------------------------------------------------------------------


class TestCitationResolutionNode:
    def test_pass_citations_untouched(self):
        text = "See 2101.00001 for details."
        citation_report = {"citations": [{"ref": "2101.00001", "status": "PASS", "note": ""}]}
        result = citation_resolution_node(text, citation_report, model="haiku")
        assert result == text

    def test_fail_citation_marked_removed(self):
        text = "As shown in 2101.00001 the result holds."
        citation_report = {
            "citations": [{"ref": "2101.00001", "status": "FAIL", "note": "dead link"}]
        }
        result = citation_resolution_node(text, citation_report, model="haiku")
        assert "[CITATION REMOVED]" in result
        assert "2101.00001" in result

    def test_nli_citation_flagged_uncertain(self):
        text = "As in 2101.00001 this contradicts prior work."
        citation_report = {
            "citations": [{"ref": "2101.00001", "status": "NLI", "note": "claim misrepresented"}]
        }
        result = citation_resolution_node(text, citation_report, model="sonnet")
        assert "[CITATION UNCERTAIN:" in result
        assert "claim misrepresented" in result

    def test_mixed_citations(self):
        text = textwrap.dedent("""\
            See ref_pass for background.
            Also ref_fail for the proof.
            And ref_nli contradicts earlier work.
        """)
        citation_report = {
            "citations": [
                {"ref": "ref_pass", "status": "PASS", "note": ""},
                {"ref": "ref_fail", "status": "FAIL", "note": ""},
                {"ref": "ref_nli", "status": "NLI", "note": "unclear entailment"},
            ]
        }
        result = citation_resolution_node(text, citation_report, model="haiku")
        assert "ref_pass" in result
        assert "[CITATION REMOVED]" in result
        assert "[CITATION UNCERTAIN:" in result

    def test_empty_report_returns_text_unchanged(self):
        text = "some text"
        result = citation_resolution_node(text, {"citations": []}, model="haiku")
        assert result == text

    def test_none_report_returns_text_unchanged(self):
        text = "some text"
        result = citation_resolution_node(text, {}, model="haiku")
        assert result == text

    def test_model_parameter_accepted(self):
        text = "ref_fail is broken."
        report = {"citations": [{"ref": "ref_fail", "status": "FAIL", "note": ""}]}
        for model in ("haiku", "sonnet", "opus", "gemini-3-flash-preview"):
            result = citation_resolution_node(text, report, model=model)
            assert "[CITATION REMOVED]" in result

    def test_only_fail_and_pass_no_nli_marking(self):
        text = "ref_fail broken. ref_pass good."
        report = {
            "citations": [
                {"ref": "ref_fail", "status": "FAIL", "note": ""},
                {"ref": "ref_pass", "status": "PASS", "note": ""},
            ]
        }
        result = citation_resolution_node(text, report, model="haiku")
        assert "[CITATION UNCERTAIN" not in result
        assert "[CITATION REMOVED]" in result

    def test_multiline_text_only_affected_lines_patched(self):
        text = "Line 1 has ref_fail.\nLine 2 is clean.\nLine 3 has ref_nli.\n"
        report = {
            "citations": [
                {"ref": "ref_fail", "status": "FAIL", "note": ""},
                {"ref": "ref_nli", "status": "NLI", "note": "uncertain"},
            ]
        }
        result = citation_resolution_node(text, report, model="haiku")
        lines = result.splitlines()
        assert "[CITATION REMOVED]" in lines[0]
        assert "clean" in lines[1]
        assert "[CITATION UNCERTAIN:" in lines[2]
