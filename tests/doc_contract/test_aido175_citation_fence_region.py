"""TASK-0: `aido validate-doc` CitationIntegrity must not lint inside code fences
or the immutable research-prompt appendix.

The flat-text CLI linter flagged the canonical ``<grounding_instructions>`` anchor —
its tier-tag definitions (``- [VERIFIABLE]: ...``) and footnote-format examples
(``[VERIFIABLE][^3][^7]``, ``[VERIFIABLE][^N]``) — as missing-URL claims and orphan
refs, even though they live inside a ```` ```text ```` fence in the immutable
``appendix_research_prompt`` region. The in-graph gate never hit this because it only
sees the synthesized body. These tests pin the fix: fence-aware + region-aware
CitationIntegrity, with genuine body-region violations still caught.
"""

from __future__ import annotations

from aido.cli_doc_contract import _validate_one
from aido.nodes.citation_enforcement import strip_fenced_code_blocks
from aido.nodes.citation_format import check_doc_citation_integrity

# A faithful slice of the canonical <grounding_instructions> anchor — the exact lines
# that tripped the flat-text linter (verbatim from docs/research/prompts/TEMPLATE.md).
ANCHOR_FENCE = """\
```text
<grounding_instructions>
When generating your final output, classify every major claim.

- [VERIFIABLE]: backed by documentation, peer-reviewed research, or official
  tech blogs (2024-2026). Carry an inline footnote ref to the source: [VERIFIABLE][^N].
- [HEURISTIC]: widely accepted best practice without a specific citation.

Citation format (mandatory for every externally-sourced claim):
- Inline: append the GFM footnote ref directly after the tier tag — [VERIFIABLE][^N].
  A claim citing multiple sources carries ascending separate refs — [VERIFIABLE][^3][^7]
  (never grouped [^3,^7]; never out of order).
- the model must not return [VERIFIABLE] without a URL you actually fetched.
    [^1]: LangChain. (2026). [Threads](https://docs.langchain.com/langsmith/threads).
</grounding_instructions>
```
"""


def _research_doc(body_region: str, appendix: str) -> str:
    """Build a minimal but structurally valid research-1.2.0 doc."""
    return (
        "---\n"
        "title: T\n"
        "category: research\n"
        'template_version: "research-1.2.0"\n'
        "status: complete\n"
        "---\n\n"
        '<!-- doc:region name="context" kind="immutable" -->\n\n'
        "## Context\n\n(none)\n\n"
        '<!-- /doc:region name="context" -->\n\n'
        '<!-- doc:region name="body" kind="replaceable" -->\n\n'
        f"{body_region}\n\n"
        '<!-- /doc:region name="body" -->\n\n'
        '<!-- doc:region name="ambiguous_items" kind="replaceable" -->\n\n'
        "(none yet)\n\n"
        '<!-- /doc:region name="ambiguous_items" -->\n\n'
        '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->\n\n'
        "## Appendix: Research Prompt\n\n"
        f"{appendix}\n\n"
        '<!-- /doc:region name="appendix_research_prompt" -->\n\n'
        '<!-- doc:region name="appendix_provenance" kind="replaceable" -->\n\n'
        "(none yet)\n\n"
        '<!-- /doc:region name="appendix_provenance" -->\n\n'
        '<!-- doc:region name="run_history" kind="append_only" -->\n\n'
        "## Run History\n\n"
        '<!-- /doc:region name="run_history" -->\n'
    )


class TestStripFencedCodeBlocks:
    def test_non_fenced_text_unchanged(self):
        text = "A claim [VERIFIABLE][^1].\n\n[^1]: [A](https://a).\n"
        assert strip_fenced_code_blocks(text) == text

    def test_fenced_content_is_blanked(self):
        text = "before\n```text\n[VERIFIABLE][^7] and [^N]\n```\nafter\n"
        out = strip_fenced_code_blocks(text)
        assert "[VERIFIABLE]" not in out
        assert "[^7]" not in out
        assert "before" in out and "after" in out

    def test_line_count_preserved(self):
        text = "a\n```\nx\ny\n```\nb\n"
        out = strip_fenced_code_blocks(text)
        assert len(out.splitlines()) == len(text.splitlines())

    def test_tilde_fence_supported(self):
        text = "a\n~~~\n[VERIFIABLE][^9]\n~~~\nb\n"
        assert "[VERIFIABLE]" not in strip_fenced_code_blocks(text)


class TestCheckDocCitationIntegrityFenceAware:
    def test_anchor_in_fence_does_not_trip_integrity(self):
        # A real, clean claim outside the fence + the anchor inside a fence.
        body = f"Real claim [VERIFIABLE][^1].\n\n[^1]: [Src](https://x).\n\n{ANCHOR_FENCE}"
        assert check_doc_citation_integrity(body) == []

    def test_genuine_orphan_outside_fence_still_flagged(self):
        body = f"Real claim [VERIFIABLE][^9].\n\n[^1]: [Src](https://x).\n\n{ANCHOR_FENCE}"
        issues = check_doc_citation_integrity(body)
        assert any("orphan footnote ref [^9]" in i for i in issues)

    def test_genuine_urlless_verifiable_outside_fence_still_flagged(self):
        body = "Bare claim [VERIFIABLE][^1].\n\n[^1]: A source with no link.\n"
        issues = check_doc_citation_integrity(body)
        assert any("no source URL" in i for i in issues)


class TestValidateDocResearchAnchor:
    def test_conformant_research_doc_has_zero_citation_integrity_errors(self, tmp_path):
        doc = tmp_path / "r.md"
        body = "Finding one [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [Src](https://x)."
        doc.write_text(_research_doc(body, ANCHOR_FENCE), encoding="utf-8")
        findings = _validate_one(doc, prior_content=None)
        citation_errs = [
            f for f in findings if f.severity == "ERROR" and "CitationIntegrity" in f.message
        ]
        assert citation_errs == []

    def test_genuine_body_violation_still_errors(self, tmp_path):
        doc = tmp_path / "r.md"
        # Orphan ref [^9] in the body region — must still be caught.
        body = "Finding one [VERIFIABLE][^9].\n\n## Sources\n\n[^1]: [Src](https://x)."
        doc.write_text(_research_doc(body, ANCHOR_FENCE), encoding="utf-8")
        findings = _validate_one(doc, prior_content=None)
        assert any(
            f.severity == "ERROR" and "CitationIntegrity" in f.message and "[^9]" in f.message
            for f in findings
        )


class TestInlineCodeSpansAndNoOnlineSource:
    def test_backticked_verifiable_and_footnote_ref_pass(self):
        body = (
            "Real claim [VERIFIABLE][^1].\n"
            "Changelog: footnotes went 26 -> 83 and `[VERIFIABLE]` claims 63 -> 136.\n"
            "Claims were downgraded from `[VERIFIABLE]` to `[INFERENCE]`; example `[^9]`.\n\n"
            "[^1]: [Src](https://example.com).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_bare_verifiable_without_url_still_fails(self):
        body = (
            "Real claim [VERIFIABLE][^1].\n"
            "Uncited bare claim [VERIFIABLE] mentioning `code`.\n\n"
            "[^1]: [Src](https://example.com).\n"
        )
        issues = check_doc_citation_integrity(body)
        assert any("no source URL" in i for i in issues)

    def test_no_online_source_located_with_justification_passes(self):
        body = (
            "Internal benchmark latency is 12ms [VERIFIABLE][^1].\n\n"
            "[^1]: Internal Benchmark Report (2026). [no online source located] "
            "(private lab measurement, not published online).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_no_online_source_located_without_justification_fails(self):
        body = (
            "Internal benchmark latency is 12ms [VERIFIABLE][^1].\n\n"
            "[^1]: [no online source located]\n"
        )
        issues = check_doc_citation_integrity(body)
        assert any("no URL or DOI" in i for i in issues)
        assert any("no source URL" in i for i in issues)

    def test_doi_only_footnote_satisfies_verifiable_claim(self):
        body = "Paper claim [VERIFIABLE][^1].\n\n[^1]: Author (2025). Study. 10.1145/3597503.\n"
        assert check_doc_citation_integrity(body) == []

    def test_multiline_footnote_definition_url_on_continuation_line_passes(self):
        body = (
            "Wrapped citation claim [VERIFIABLE][^1].\n"
            "Second claim [VERIFIABLE][^2].\n\n"
            "[^1]: Organization (2026). Long Citation Title.\n"
            "    [Official Documentation](https://example.com/wrapped-url).\n"
            "    Verified accessible 2026-09-04.\n"
            "[^2]: [Direct](https://example.com/direct).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_multiline_footnote_definition_without_any_url_still_fails(self):
        body = (
            "Wrapped citation claim [VERIFIABLE][^1].\n\n"
            "[^1]: Organization (2026). Long Citation Title.\n"
            "    Still no link on continuation line.\n"
        )
        issues = check_doc_citation_integrity(body)
        assert any("no URL or DOI" in i for i in issues)
        assert any("no source URL" in i for i in issues)

    def test_repo_relative_md_link_in_footnote_satisfies_verifiable_claim(self):
        body = (
            "Internal synthesis finding [VERIFIABLE][^1].\n\n"
            "[^1]: [Long Audit Loop Synthesis](../analysis/2026-08-31-synthesis.md#context).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_repo_relative_md_link_inline_after_verifiable_satisfies_integrity(self):
        body = (
            "External fact [VERIFIABLE][^1].\n"
            "Internal finding [VERIFIABLE] ([Synthesis](../analysis/2026-08-31-synthesis.md#context)).\n\n"
            "[^1]: [External](https://example.com/fact).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_non_markdown_relative_link_still_fails_citation_integrity(self):
        body = "Claim citing plain text [VERIFIABLE][^1].\n\n[^1]: [Notes](not-a-doc-or-url).\n"
        issues = check_doc_citation_integrity(body)
        assert any("no URL or DOI" in i for i in issues)
        assert any("no source URL" in i for i in issues)
