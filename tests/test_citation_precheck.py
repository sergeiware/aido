"""Tests for citation presence pre-check (TASK-0 T-07)."""

import pytest

from aido.research.citation_precheck import has_research_citations


class TestHasResearchCitations:
    def test_arxiv_colon_format(self):
        assert has_research_citations("See arXiv:2310.05920 for details.")

    def test_arxiv_url_format(self):
        assert has_research_citations("Paper at arxiv.org/abs/2205.01068 demonstrates this.")

    def test_arxiv_case_insensitive(self):
        assert has_research_citations("Referenced in ArXiv:2401.00001.")

    def test_doi_standard(self):
        assert has_research_citations("Published as doi 10.1145/3292500.3330851.")

    def test_doi_short_suffix(self):
        assert has_research_citations("10.1038/nature09410 confirmed the results.")

    def test_acl_anthology_long(self):
        assert has_research_citations("Cited in 2023.acl-long.42.")

    def test_acl_anthology_emnlp(self):
        assert has_research_citations("Findings from 2022.emnlp-main.100.")

    def test_acl_anthology_findings(self):
        assert has_research_citations("See 2024.findings-acl.17 for ablations.")

    def test_empty_string_returns_false(self):
        assert not has_research_citations("")

    def test_none_like_empty_returns_false(self):
        assert not has_research_citations("   ")

    def test_plain_text_no_citations(self):
        assert not has_research_citations(
            "This is a plain text paragraph with no citations at all."
        )

    def test_url_without_doi_prefix_returns_false(self):
        assert not has_research_citations("See https://example.com/paper for more.")

    def test_multiple_citation_types_returns_true(self):
        text = "See arXiv:2310.05920 and 10.1145/3292500.3330851 and 2023.acl-long.42."
        assert has_research_citations(text)

    def test_large_text_performance(self):
        # 50k chars of text with one arXiv id — must complete quickly
        long_text = "word " * 10000 + "arXiv:2301.07041" + " word" * 100
        assert has_research_citations(long_text)

    @pytest.mark.parametrize(
        "citation",
        [
            "arXiv:2310.05920",
            "arxiv:2205.01068",
            "arxiv.org/abs/2401.00001",
            "10.1145/3292500.3330851",
            "10.18653/v1/2023.acl-long.42",
            "2023.acl-long.42",
            "2022.emnlp-main.100",
        ],
    )
    def test_each_citation_format_detected(self, citation):
        assert has_research_citations(f"Reference: {citation}.")
