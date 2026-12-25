"""Validate non-arXiv citations (DOI, ACL, OpenReview) via expanded source pipeline."""

from __future__ import annotations

from . import body_text as body_text_mod
from . import core_client, dblp_client, openalex_client, openreview_client, unpaywall_client
from .extractor import NonArxivCitation
from .reporter import CitationResult, compute_verdict
from .validator_config import ValidatorConfig


def validate_doi(
    citation: NonArxivCitation,
    s2_client,
    crossref_client,
    *,
    nli_module=None,
    config: ValidatorConfig | None = None,
) -> CitationResult:
    """Validate a DOI/ACL/OpenReview citation.

    Existence pipeline: S2 → CrossRef → OpenAlex → DBLP (config-controlled)
    Body text pipeline: S2 snippet → Unpaywall → CORE → venue-specific PDF (config-controlled)
    """
    if config is None:
        config = ValidatorConfig()

    result = CitationResult(
        citation_type=citation.citation_type,
        id=citation.doi,
        raw=citation.raw,
        claim=citation.claim,
        source_line=citation.source_line,
    )

    s2_meta = None

    # Step 1: S2 lookup
    if config.existence.semantic_scholar and citation.citation_type in ("doi", "acl"):
        s2_meta = s2_client.get_paper_by_doi(citation.doi)
        result.s2_found = s2_meta.found
        result.s2_title = s2_meta.title or ""

    # Step 2: CrossRef lookup
    if config.existence.crossref and citation.citation_type in ("doi", "acl"):
        cr_meta = crossref_client.get_by_doi(citation.doi)
        result.crossref_found = cr_meta.found
        result.crossref_title = cr_meta.title or ""

    # Step 3: OpenAlex fallback
    if (
        config.existence.openalex
        and not result.s2_found
        and citation.citation_type in ("doi", "acl")
    ):
        oa_meta = openalex_client.get_by_doi(citation.doi)
        result.openalex_found = oa_meta.found
        result.openalex_title = oa_meta.title or ""

    # Step 4: DBLP fallback — title search using the claim (best proxy for title)
    paper_found_so_far = result.s2_found or result.crossref_found or result.openalex_found
    if config.existence.dblp and not paper_found_so_far and citation.claim:
        dblp_meta = dblp_client.search(citation.claim[:100])
        result.dblp_found = dblp_meta.found
        result.dblp_title = dblp_meta.title or ""

    # For OpenReview: check via OpenReview API directly
    paper_found = (
        result.s2_found or result.crossref_found or result.openalex_found or result.dblp_found
    )
    openreview_meta = None
    if citation.citation_type == "openreview":
        openreview_meta = openreview_client.get_paper(citation.doi)
        if openreview_meta.found:
            paper_found = True
            if not result.s2_title:
                result.s2_title = openreview_meta.title  # use as title proxy

    if not paper_found:
        result.verdict = "FAIL"
        result.notes = [
            "Paper not found in S2, CrossRef, OpenAlex, DBLP, or OpenReview — ID may be fabricated"
        ]
        return result

    # Step 5: S2 snippet search
    snippet_hit = False
    if config.body_text.s2_snippet and result.s2_found and citation.claim:
        paper_ref = getattr(s2_meta, "paper_id", None) or f"DOI:{citation.doi}"
        snippet_result = s2_client.search_snippet_by_paper_id(citation.claim, paper_ref)
        if snippet_result.found and snippet_result.snippets:
            result.s2_snippet_found = True
            result.best_snippet = snippet_result.snippets[0]
            result.body_text_source = "s2_snippet"
            snippet_hit = True

    # Step 6: Unpaywall OA PDF
    if (
        not snippet_hit
        and config.body_text.unpaywall
        and citation.citation_type in ("doi", "acl")
        and citation.claim
    ):
        upw = unpaywall_client.get_oa_pdf_url(citation.doi)
        if upw.found and upw.pdf_url:
            text = body_text_mod.fetch_url_pdf_text(upw.pdf_url)
            if text:
                found, snippet = body_text_mod.find_claim_in_text(citation.claim, text)
                if found:
                    result.body_text_found = True
                    result.best_snippet = snippet
                    result.body_text_source = "unpaywall"
                    snippet_hit = True

    # Step 7: CORE OA PDF
    if (
        not snippet_hit
        and config.body_text.core
        and citation.citation_type in ("doi", "acl")
        and citation.claim
    ):
        core_res = core_client.get_by_doi(citation.doi)
        if core_res.found and core_res.download_url:
            text = body_text_mod.fetch_url_pdf_text(core_res.download_url)
            if text:
                found, snippet = body_text_mod.find_claim_in_text(citation.claim, text)
                if found:
                    result.body_text_found = True
                    result.best_snippet = snippet
                    result.body_text_source = "core"
                    snippet_hit = True

    # Step 8: ACL PDF (ACL-specific)
    if (
        not snippet_hit
        and config.body_text.acl_pdf
        and citation.citation_type == "acl"
        and citation.claim
    ):
        acl_id = citation.doi.replace("10.18653/v1/", "")
        acl_pdf_url = f"https://aclanthology.org/{acl_id}.pdf"
        text = body_text_mod.fetch_url_pdf_text(acl_pdf_url)
        if text:
            found, snippet = body_text_mod.find_claim_in_text(citation.claim, text)
            if found:
                result.body_text_found = True
                result.best_snippet = snippet
                result.body_text_source = "acl_pdf"
                snippet_hit = True

    # Step 9: OpenReview PDF (OpenReview-specific)
    # Deliberately NOT collapsed into the inner `if` (SIM102 suppressed on the
    # condition line below, where ruff reports it): the outer gate is "should we
    # try OpenReview at all", the inner is "do we have a usable PDF URL".
    # Collapsing produces a 6-term `and` chain spanning two unrelated concerns.
    if (  # noqa: SIM102
        not snippet_hit
        and config.body_text.openreview_pdf
        and citation.citation_type == "openreview"
        and citation.claim
    ):
        if openreview_meta and openreview_meta.pdf_url:
            text = body_text_mod.fetch_url_pdf_text(openreview_meta.pdf_url)
            if text:
                found, snippet = body_text_mod.find_claim_in_text(citation.claim, text)
                if found:
                    result.body_text_found = True
                    result.best_snippet = snippet
                    result.body_text_source = "openreview_pdf"
                    snippet_hit = True

    # NLI entailment
    if snippet_hit and nli_module is not None and result.best_snippet:
        try:
            nli_result = nli_module.classify(
                premise=result.best_snippet,
                hypothesis=citation.claim,
            )
            result.nli_label = nli_result.label
            result.nli_score = nli_result.score
        except Exception:
            pass

    compute_verdict(result)
    return result
