"""Markdown report rendering for non-arXiv citations."""

from datetime import UTC, datetime

from aido.citation_validator.reporter import (
    CitationResult,
    DocReport,
    write_markdown,
)


def _make_report(*results: CitationResult) -> DocReport:
    return DocReport(
        path="docs/research/example.md",
        run_at=datetime.now(UTC).isoformat(),
        citations=list(results),
    )


def test_given_doi_pass_when_report_written_then_non_arxiv_section_appears(tmp_path):
    out = tmp_path / "report.md"
    result = CitationResult(
        citation_type="doi",
        id="10.1/ok",
        raw="https://doi.org/10.1/ok",
        source_line=3,
        verdict="PASS",
        s2_found=True,
        s2_title="OK Paper",
    )
    write_markdown([_make_report(result)], out)

    text = out.read_text(encoding="utf-8")
    assert "### Non-arXiv Citations" in text
    assert "10.1/ok" in text
    assert "PASS" in text


def test_given_existence_only_verdict_when_report_written_then_distinct_badge_renders(tmp_path):
    out = tmp_path / "report.md"
    result = CitationResult(
        citation_type="doi",
        id="10.2/paywalled",
        raw="doi: 10.2/paywalled",
        source_line=12,
        verdict="EXISTENCE_ONLY",
        crossref_found=True,
        crossref_title="Behind Paywall",
        notes=["Claim unverifiable — open access body text not available"],
    )
    write_markdown([_make_report(result)], out)

    text = out.read_text(encoding="utf-8")
    assert "EXISTENCE_ONLY" in text
    # Should use a distinct badge (magnifying glass), not a WARN/FAIL icon
    assert "🔎" in text


def test_given_mixed_verdicts_when_report_written_then_summary_line_present(tmp_path):
    out = tmp_path / "report.md"
    results = [
        CitationResult(citation_type="doi", id="10.1/a", raw="", source_line=1, verdict="PASS"),
        CitationResult(citation_type="doi", id="10.1/b", raw="", source_line=2, verdict="PASS"),
        CitationResult(
            citation_type="doi", id="10.1/c", raw="", source_line=3, verdict="EXISTENCE_ONLY"
        ),
        CitationResult(citation_type="doi", id="10.1/d", raw="", source_line=4, verdict="WARN"),
        CitationResult(citation_type="doi", id="10.1/e", raw="", source_line=5, verdict="FAIL"),
    ]
    write_markdown([_make_report(*results)], out)

    text = out.read_text(encoding="utf-8")
    assert "5 DOI citations" in text
    assert "2 PASS" in text
    assert "1 EXISTENCE_ONLY" in text
    assert "1 WARN" in text
    assert "1 FAIL" in text


def test_given_no_non_arxiv_citations_when_report_written_then_section_absent(tmp_path):
    out = tmp_path / "report.md"
    report = DocReport(
        path="docs/research/example.md",
        run_at=datetime.now(UTC).isoformat(),
    )
    write_markdown([report], out)

    text = out.read_text(encoding="utf-8")
    assert "### Non-arXiv Citations" not in text
    assert "DOI citations" not in text


def test_given_existence_only_result_when_report_written_then_details_block_present(tmp_path):
    out = tmp_path / "report.md"
    result = CitationResult(
        citation_type="doi",
        id="10.2/x",
        raw="",
        source_line=1,
        verdict="EXISTENCE_ONLY",
        crossref_title="A Real Paper",
        claim="The model achieves 99% accuracy.",
        notes=["Claim unverifiable — open access body text not available"],
    )
    write_markdown([_make_report(result)], out)

    text = out.read_text(encoding="utf-8")
    assert "<details>" in text
    assert "The model achieves 99% accuracy" in text
    assert "A Real Paper" in text
