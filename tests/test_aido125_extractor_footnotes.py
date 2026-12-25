"""TASK-0 T-07: citation-validator extractor learns `[^N]:` footnote defs (D11).

Adds structured footnote-def parsing (title + url) and a malformed-def report, while
preserving every existing extraction path — a parity AC per path (arXiv URL, arXiv ref,
DOI URL, DOI prefix, ACL, OpenReview, plain markdown link, unknown venue, bullet Sources).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aido.citation_validator.extractor import extract


def _doc(tmp_path, body: str) -> Path:
    p = tmp_path / "doc.md"
    p.write_text(body, encoding="utf-8")
    return p


class TestFootnoteDefParsing:
    def test_extracts_title_and_url_from_footnote_def(self, tmp_path):
        body = "Claim [VERIFIABLE][^1].\n\n[^1]: LangChain. (2026). [Threads](https://docs.langchain.com/threads). Docs.\n"
        out = extract(_doc(tmp_path, body))
        assert len(out.footnote_defs) == 1
        fn = out.footnote_defs[0]
        assert fn.label == "1"
        assert fn.title == "Threads"
        assert fn.url == "https://docs.langchain.com/threads"

    def test_malformed_def_without_url_is_reported(self, tmp_path):
        body = "Claim [VERIFIABLE][^1].\n\n[^1]: A print-only book, no link.\n"
        out = extract(_doc(tmp_path, body))
        assert len(out.malformed_footnote_defs) == 1
        assert out.malformed_footnote_defs[0].label == "1"

    def test_bare_url_footnote_def(self, tmp_path):
        body = "Claim [VERIFIABLE][^2].\n\n[^2]: Title https://example.com/p\n"
        out = extract(_doc(tmp_path, body))
        assert out.footnote_defs[0].url == "https://example.com/p"
        assert out.malformed_footnote_defs == []


class TestParityExistingPaths:
    def test_arxiv_url_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "See https://arxiv.org/abs/2307.03172 for detail.\n"))
        assert any(c.arxiv_id == "2307.03172" for c in out.citations)

    def test_arxiv_bare_ref_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "As shown in arXiv:2406.15981.\n"))
        assert any(c.arxiv_id == "2406.15981" for c in out.citations)

    def test_doi_url_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "Per https://doi.org/10.1145/3597503 the result holds.\n"))
        assert any(c.doi == "10.1145/3597503" for c in out.non_arxiv_citations)

    def test_doi_prefix_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "See doi:10.1109/5.771073 for the method.\n"))
        assert any("10.1109/5.771073" in c.doi for c in out.non_arxiv_citations)

    def test_acl_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "From https://aclanthology.org/2020.acl-main.1 we see.\n"))
        assert any(c.citation_type == "acl" for c in out.non_arxiv_citations)

    def test_openreview_still_extracted(self, tmp_path):
        out = extract(_doc(tmp_path, "See https://openreview.net/forum?id=AbC123 here.\n"))
        assert any(c.citation_type == "openreview" for c in out.non_arxiv_citations)

    def test_plain_markdown_link_url_collected(self, tmp_path):
        out = extract(_doc(tmp_path, "Read [the docs](https://example.com/guide).\n"))
        assert "https://example.com/guide" in out.urls

    def test_bullet_sources_still_parse_urls(self, tmp_path):
        # Dual-format window: a legacy bullet `## Sources` doc still yields URLs.
        body = "## Sources\n\n- [Threads](https://docs.langchain.com/threads) — docs\n"
        out = extract(_doc(tmp_path, body))
        assert "https://docs.langchain.com/threads" in out.urls
        assert out.footnote_defs == []  # no [^N]: defs in a bullet doc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
