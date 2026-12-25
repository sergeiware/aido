"""Validate DOI citations via mocked S2 + CrossRef clients."""

import pytest

# citation_validator requires arxiv; skip entire module if not installed.
pytest.importorskip("arxiv")

from unittest.mock import MagicMock, patch

from aido.citation_validator import doi_validator
from aido.citation_validator.crossref_client import CrossrefMeta
from aido.citation_validator.extractor import NonArxivCitation
from aido.citation_validator.openalex_client import OpenAlexMeta
from aido.citation_validator.s2_client import PaperMeta, SnippetResult
from aido.citation_validator.validator_config import ValidatorConfig


def _citation(doi="10.1145/3442188.3445922", claim="Large models memorize training data."):
    return NonArxivCitation(
        doi=doi,
        raw=f"https://doi.org/{doi}",
        context_line=f"Reference: https://doi.org/{doi}",
        source_line=7,
        claim=claim,
    )


def _s2_mock(found=True, title="Parrots", paper_id="abc123", has_open_access=False, snippets=None):
    mock = MagicMock()
    mock.get_paper_by_doi.return_value = PaperMeta(
        found=found,
        title=title,
        authors=["A. Author"],
        year=2021,
        paper_id=paper_id,
        has_open_access_pdf=has_open_access,
    )
    mock.search_snippet_by_paper_id.return_value = SnippetResult(
        found=bool(snippets),
        snippets=snippets or [],
    )
    return mock


def _crossref_mock(found=True, title="Parrots"):
    mock = MagicMock()
    mock.get_by_doi.return_value = CrossrefMeta(
        found=found,
        title=title,
        authors=["A. Author"],
        year=2021,
    )
    return mock


def _no_existence_fallbacks():
    """Patch OpenAlex/DBLP so only S2+CrossRef decide existence in tests."""
    return patch.multiple(
        "aido.citation_validator.doi_validator",
        openalex_client=MagicMock(get_by_doi=MagicMock(return_value=OpenAlexMeta(found=False))),
        dblp_client=MagicMock(search=MagicMock(return_value=MagicMock(found=False, title=""))),
        unpaywall_client=MagicMock(get_oa_pdf_url=MagicMock(return_value=MagicMock(found=False))),
        core_client=MagicMock(get_by_doi=MagicMock(return_value=MagicMock(found=False))),
        openreview_client=MagicMock(get_paper=MagicMock(return_value=MagicMock(found=False))),
    )


def test_given_s2_and_crossref_found_with_snippet_when_validated_then_pass(tmp_path):
    s2 = _s2_mock(snippets=["Large models memorize training data as shown."])
    crossref = _crossref_mock()
    citation = _citation()

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(citation, s2, crossref)

    assert result.verdict == "PASS"
    assert result.s2_found
    assert result.crossref_found
    assert result.best_snippet


def test_given_paper_found_no_snippet_no_open_access_when_validated_then_existence_only(tmp_path):
    s2 = _s2_mock(has_open_access=False, snippets=None)
    crossref = _crossref_mock()

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(_citation(), s2, crossref)

    assert result.verdict == "EXISTENCE_ONLY"
    assert "body text not available" in " ".join(result.notes).lower()


def test_given_neither_s2_nor_crossref_found_when_validated_then_fail(tmp_path):
    s2 = _s2_mock(found=False)
    crossref = _crossref_mock(found=False)

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(_citation(), s2, crossref)

    assert result.verdict == "FAIL"
    notes_joined = " ".join(result.notes).lower()
    assert "fabricated" in notes_joined or "not found" in notes_joined


def test_given_only_crossref_found_when_validated_then_existence_only(tmp_path):
    s2 = _s2_mock(found=False)
    crossref = _crossref_mock(found=True)

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(_citation(), s2, crossref)

    # Paper exists (per CrossRef) but no S2 snippet possible → EXISTENCE_ONLY
    # (we can't verify the claim, but the paper is confirmed real)
    assert result.verdict == "EXISTENCE_ONLY"
    assert result.crossref_found
    assert not result.s2_found


def test_given_open_access_paper_but_no_snippet_when_validated_then_existence_only(tmp_path):
    # In the expanded pipeline, when all body text sources fail, non-arxiv
    # verdict is EXISTENCE_ONLY regardless of the has_open_access_pdf flag
    # (which was a best-effort S2 hint in the old pipeline).
    s2 = _s2_mock(has_open_access=True, snippets=None)
    crossref = _crossref_mock()

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(_citation(), s2, crossref)

    assert result.verdict == "EXISTENCE_ONLY"
    assert "body text not available" in " ".join(result.notes).lower()


def test_given_s2_only_hit_with_snippet_when_validated_then_pass(tmp_path):
    s2 = _s2_mock(snippets=["Matches the claim exactly."])
    crossref = _crossref_mock(found=False)
    citation = _citation()

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(citation, s2, crossref)

    # CrossRef miss alone shouldn't block PASS when S2 confirms with a snippet
    assert result.verdict == "PASS"
    assert result.s2_found
    assert not result.crossref_found


def test_given_nli_contradiction_when_validated_then_warn(tmp_path):
    s2 = _s2_mock(snippets=["Some retrieved snippet."])
    crossref = _crossref_mock()

    nli_mock = MagicMock()
    nli_result = MagicMock()
    nli_result.label = "CONTRADICTION"
    nli_result.score = 0.9
    nli_mock.classify.return_value = nli_result

    with _no_existence_fallbacks():
        result = doi_validator.validate_doi(_citation(), s2, crossref, nli_module=nli_mock)

    assert result.verdict == "WARN"
    assert result.nli_label == "CONTRADICTION"


def test_given_successful_validation_when_called_then_s2_get_paper_by_doi_invoked(tmp_path):
    s2 = _s2_mock(snippets=["ok"])
    crossref = _crossref_mock()

    with _no_existence_fallbacks():
        doi_validator.validate_doi(_citation(doi="10.1/test"), s2, crossref)

    s2.get_paper_by_doi.assert_called_once_with("10.1/test")
    crossref.get_by_doi.assert_called_once_with("10.1/test")


def test_given_disabled_semantic_scholar_in_config_when_validated_then_s2_not_called(tmp_path):
    s2 = _s2_mock(snippets=["ok"])
    crossref = _crossref_mock()
    config = ValidatorConfig()
    config.existence.semantic_scholar = False

    with _no_existence_fallbacks():
        doi_validator.validate_doi(_citation(), s2, crossref, config=config)

    s2.get_paper_by_doi.assert_not_called()
