"""Extraction of non-arXiv (DOI / ACL) citations from markdown research docs."""

from pathlib import Path

from aido.citation_validator import extractor


def _write(tmp_path: Path, body: str) -> Path:
    doc = tmp_path / "sample.md"
    doc.write_text(body, encoding="utf-8")
    return doc


def test_given_doi_org_url_when_extracted_then_non_arxiv_citation_emitted(tmp_path):
    doc = _write(
        tmp_path,
        "See the paper https://doi.org/10.1145/3442188.3445922 for details.\n",
    )
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1
    assert result.non_arxiv_citations[0].doi == "10.1145/3442188.3445922"
    assert "doi.org/10.1145/3442188.3445922" in result.non_arxiv_citations[0].raw


def test_given_dx_doi_url_when_extracted_then_non_arxiv_citation_emitted(tmp_path):
    doc = _write(tmp_path, "Ref: http://dx.doi.org/10.1038/nature12373\n")
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1
    assert result.non_arxiv_citations[0].doi == "10.1038/nature12373"


def test_given_doi_prefix_when_extracted_then_non_arxiv_citation_emitted(tmp_path):
    doc = _write(tmp_path, "As shown in doi: 10.1109/TPAMI.2021.9999999 (fig 2).\n")
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1
    assert result.non_arxiv_citations[0].doi == "10.1109/TPAMI.2021.9999999"


def test_given_uppercase_doi_prefix_when_extracted_then_non_arxiv_citation_emitted(tmp_path):
    doc = _write(tmp_path, "Reference: DOI: 10.5555/abc.1234\n")
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1
    assert result.non_arxiv_citations[0].doi == "10.5555/abc.1234"


def test_given_acl_anthology_url_when_extracted_then_synthesized_doi_emitted(tmp_path):
    doc = _write(
        tmp_path,
        "See the ACL paper https://aclanthology.org/2020.acl-main.703 for BERT insights.\n",
    )
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1
    assert result.non_arxiv_citations[0].doi == "10.18653/v1/2020.acl-main.703"


def test_given_arxiv_and_doi_on_same_line_when_extracted_then_not_double_counted(tmp_path):
    doc = _write(
        tmp_path,
        "Attention is all you need: https://arxiv.org/abs/1706.03762 "
        "(DOI: 10.5555/3295222.3295349).\n",
    )
    result = extractor.extract(doc)

    # arXiv citation still emitted
    assert len(result.citations) == 1
    assert result.citations[0].arxiv_id == "1706.03762"
    # DOI on same line must NOT be emitted as standalone non-arxiv citation
    assert result.non_arxiv_citations == []


def test_given_bare_10_prefix_not_doi_url_when_extracted_then_not_treated_as_doi(tmp_path):
    # D1 Option A: only explicit markers (doi.org/ URLs or doi: prefix) count.
    # Bare "10.XXXX/..." without marker should NOT be extracted as a DOI citation.
    doc = _write(
        tmp_path,
        "Version 10.1234/x.y is deployed.\n",
    )
    result = extractor.extract(doc)

    assert result.non_arxiv_citations == []


def test_given_duplicate_dois_when_extracted_then_deduplicated(tmp_path):
    doc = _write(
        tmp_path,
        "First mention: https://doi.org/10.1145/3442188.3445922\n"
        "\n"
        "Second mention (same paper): doi: 10.1145/3442188.3445922\n",
    )
    result = extractor.extract(doc)

    assert len(result.non_arxiv_citations) == 1


def test_given_context_line_when_extracted_then_stored_on_citation(tmp_path):
    doc = _write(
        tmp_path,
        "Meta-learning reduces training time by 40% (https://doi.org/10.1038/nature12373).\n",
    )
    result = extractor.extract(doc)

    citation = result.non_arxiv_citations[0]
    assert "Meta-learning reduces training time by 40%" in citation.context_line
    assert citation.source_line == 1


def test_given_no_doi_or_arxiv_when_extracted_then_empty_non_arxiv_list(tmp_path):
    doc = _write(tmp_path, "Just some plain prose with no citations at all.\n")
    result = extractor.extract(doc)

    assert result.non_arxiv_citations == []
    assert result.citations == []
