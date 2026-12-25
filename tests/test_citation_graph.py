"""Tests for TASK-0: citation validation first-class graph."""

from __future__ import annotations

from unittest.mock import patch

from aido.graphs_citation import (
    build_citation_validation_graph,
    precheck_node,
    resolution_node,
    validation_node,
    write_node,
)
from aido.state import CitationValidationMixin, ResearchState

# ---------------------------------------------------------------------------
# precheck_node
# ---------------------------------------------------------------------------


class TestPrecheckNode:
    def test_skips_when_no_citations(self):
        result = precheck_node({"doc_text": "# Hello\nThis doc has no citations."})
        assert result["citation_skipped"] is True

    def test_not_skipped_when_arxiv_present(self):
        result = precheck_node({"doc_text": "See arXiv:2301.00001 for details."})
        assert result["citation_skipped"] is False

    def test_not_skipped_when_doi_present(self):
        result = precheck_node({"doc_text": "See 10.1234/example for details."})
        assert result["citation_skipped"] is False

    def test_reads_file_when_no_doc_text(self, tmp_path):
        doc = tmp_path / "test.md"
        doc.write_text("See arXiv:2301.00001", encoding="utf-8")
        result = precheck_node({"doc_path": str(doc)})
        assert result["citation_skipped"] is False
        assert "arXiv:2301.00001" in result["doc_text"]

    def test_skips_when_file_missing(self, tmp_path):
        result = precheck_node({"doc_path": str(tmp_path / "missing.md")})
        assert result["citation_skipped"] is True

    def test_populates_doc_text_in_output(self):
        result = precheck_node({"doc_text": "hello"})
        assert result["doc_text"] == "hello"


# ---------------------------------------------------------------------------
# validation_node
# ---------------------------------------------------------------------------


class TestValidationNode:
    def test_calls_citation_validation_node(self):
        fake_report = {
            "citations": [{"ref": "2301.00001", "status": "PASS", "note": ""}],
            "error": None,
        }
        with patch(
            "aido.graphs_citation.citation_validation_node", return_value=fake_report
        ) as mock_cv:
            result = validation_node({"doc_text": "arXiv:2301.00001"})
        mock_cv.assert_called_once_with("arXiv:2301.00001", no_llm=False)
        assert result["citation_report"] == fake_report

    def test_passes_no_llm_flag(self):
        with patch(
            "aido.graphs_citation.citation_validation_node",
            return_value={"citations": [], "error": None},
        ) as mock_cv:
            validation_node({"doc_text": "text", "no_llm": True})
        mock_cv.assert_called_once_with("text", no_llm=True)

    def test_handles_empty_doc_text(self):
        with patch(
            "aido.graphs_citation.citation_validation_node",
            return_value={"citations": [], "error": None},
        ):
            result = validation_node({})
        assert "citation_report" in result


# ---------------------------------------------------------------------------
# resolution_node
# ---------------------------------------------------------------------------


class TestResolutionNode:
    def test_calls_citation_resolution_node(self):
        report = {"citations": [], "error": None}
        with patch(
            "aido.graphs_citation.citation_resolution_node", return_value="patched"
        ) as mock_cr:
            result = resolution_node({"doc_text": "original", "citation_report": report})
        mock_cr.assert_called_once_with("original", report, "haiku")
        assert result["resolved_text"] == "patched"

    def test_uses_resolution_model_from_state(self):
        with patch("aido.graphs_citation.citation_resolution_node", return_value="out") as mock_cr:
            resolution_node({"doc_text": "text", "citation_report": {}, "resolution_model": "opus"})
        mock_cr.assert_called_once_with("text", {}, "opus")


# ---------------------------------------------------------------------------
# write_node
# ---------------------------------------------------------------------------


class TestWriteNode:
    def test_writes_resolved_text_to_doc_path(self, tmp_path):
        doc = tmp_path / "out.md"
        write_node({"doc_path": str(doc), "resolved_text": "# patched\n"})
        assert doc.read_text() == "# patched\n"

    def test_skips_when_no_doc_path(self):
        result = write_node({"resolved_text": "content"})
        assert result == {}

    def test_skips_when_no_resolved_text(self, tmp_path):
        doc = tmp_path / "out.md"
        doc.write_text("original")
        write_node({"doc_path": str(doc), "resolved_text": ""})
        assert doc.read_text() == "original"


# ---------------------------------------------------------------------------
# build_citation_validation_graph — importability and basic routing
# ---------------------------------------------------------------------------


class TestBuildCitationValidationGraph:
    def test_graph_is_importable_and_compilable(self):
        graph = build_citation_validation_graph()
        assert graph is not None

    def test_skips_to_end_when_no_citations(self):
        graph = build_citation_validation_graph()
        result = graph.invoke({"doc_text": "# Hello\nNo citations here."})
        assert result.get("citation_skipped") is True
        assert "citation_report" not in result

    def test_runs_validation_when_citations_present(self):
        fake_report = {
            "citations": [{"ref": "2301.00001", "status": "PASS", "note": ""}],
            "error": None,
        }
        graph = build_citation_validation_graph()
        with patch("aido.graphs_citation.citation_validation_node", return_value=fake_report):
            with patch("aido.graphs_citation.citation_resolution_node", return_value="resolved"):
                result = graph.invoke({"doc_text": "See arXiv:2301.00001"})
        assert result.get("citation_report") == fake_report
        assert result.get("resolved_text") == "resolved"
        assert not result.get("citation_skipped")

    def test_write_node_writes_when_patch_mode(self, tmp_path):
        doc = tmp_path / "test.md"
        doc.write_text("See arXiv:2301.00001")
        fake_report = {"citations": [], "error": None}
        graph = build_citation_validation_graph()
        with patch("aido.graphs_citation.citation_validation_node", return_value=fake_report):
            with patch(
                "aido.graphs_citation.citation_resolution_node", return_value="patched content"
            ):
                graph.invoke(
                    {
                        "doc_path": str(doc),
                        "doc_text": "See arXiv:2301.00001",
                        "patch_mode": True,
                    }
                )
        assert doc.read_text() == "patched content"

    def test_write_node_skipped_without_patch_mode(self, tmp_path):
        doc = tmp_path / "test.md"
        original = "See arXiv:2301.00001"
        doc.write_text(original)
        fake_report = {"citations": [], "error": None}
        graph = build_citation_validation_graph()
        with patch("aido.graphs_citation.citation_validation_node", return_value=fake_report):
            with patch("aido.graphs_citation.citation_resolution_node", return_value="patched"):
                graph.invoke(
                    {
                        "doc_path": str(doc),
                        "doc_text": original,
                    }
                )
        assert doc.read_text() == original


# ---------------------------------------------------------------------------
# CitationValidationMixin importable from aido.state
# ---------------------------------------------------------------------------


class TestCitationValidationMixinExport:
    def test_mixin_importable(self):
        assert CitationValidationMixin is not None

    def test_mixin_has_expected_fields(self):
        fields = set(CitationValidationMixin.__annotations__)
        assert fields >= {
            "doc_path",
            "doc_text",
            "citation_report",
            "resolved_text",
            "citation_skipped",
        }

    def test_research_state_has_mixin_fields(self):
        mixin_fields = set(CitationValidationMixin.__annotations__)
        all_research_fields = {}
        for base in ResearchState.__mro__:
            all_research_fields.update(getattr(base, "__annotations__", {}))
        assert mixin_fields <= set(all_research_fields)
