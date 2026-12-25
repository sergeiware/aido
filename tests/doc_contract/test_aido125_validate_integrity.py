"""TASK-0 T-04b: cross-kind footnote-integrity check in `aido validate-doc` (D5).

Integrity-only (no provenance ledger, no NLI), opt-in by numeric footnote-definition
presence so any citation-bearing kind is checked without false positives on the `[^N]`
prose placeholders our design/plan docs use.
"""

from __future__ import annotations

from aido.nodes.citation_format import check_doc_citation_integrity


class TestCheckDocCitationIntegrity:
    def test_orphan_ref_is_flagged(self):
        body = "Claim [VERIFIABLE][^9].\n\n[^1]: [A](https://a).\n"
        issues = check_doc_citation_integrity(body)
        assert any("orphan footnote ref [^9]" in i for i in issues)

    def test_orphan_def_is_flagged(self):
        body = "Only [VERIFIABLE][^1].\n\n[^1]: [A](https://a).\n[^2]: [B](https://b).\n"
        issues = check_doc_citation_integrity(body)
        assert any("orphan footnote def [^2]" in i for i in issues)

    def test_urlless_def_is_flagged(self):
        body = "Claim [VERIFIABLE][^1].\n\n[^1]: A source with no link.\n"
        issues = check_doc_citation_integrity(body)
        assert any("footnote def [^1] has no URL or DOI" in i for i in issues)

    def test_doi_link_satisfies_url_or_doi(self):
        # The standard renders a DOI as a doi.org link (an http URL the gate recognizes).
        body = "Claim [VERIFIABLE][^1].\n\n[^1]: Author. (2026). Title. https://doi.org/10.1145/3597503\n"
        assert check_doc_citation_integrity(body) == []

    def test_bare_doi_counts_for_def_presence(self):
        # A bare DOI (no doi.org link) still satisfies the def-level URL-or-DOI presence
        # check, even though the canonical form is the doi.org link.
        body = "[INFERENCE] reasoning only.\n\n[^1]: Author. Title. 10.1145/3597503\n\nUse [^1].\n"
        issues = check_doc_citation_integrity(body)
        assert not any("no URL or DOI" in i for i in issues)

    def test_urlless_verifiable_claim_is_flagged(self):
        # A [VERIFIABLE] line whose footnote def carries no URL -> missing-URL violation.
        body = "Grouping by thread id [VERIFIABLE][^1].\n\n[^1]: A source with no link.\n"
        issues = check_doc_citation_integrity(body)
        assert any("no source URL" in i for i in issues)

    def test_clean_doc_passes(self):
        body = "Grouping by thread id [VERIFIABLE][^1].\n\n[^1]: [Threads](https://t).\n"
        assert check_doc_citation_integrity(body) == []

    def test_no_footnotes_passes(self):
        assert check_doc_citation_integrity("A plain doc, no footnotes at all.") == []

    def test_prose_placeholder_label_ignored(self):
        # `[^N]` (literal N) in prose must NOT register as an orphan when real numeric
        # defs exist — the cross-kind check is numeric-label only.
        body = "Inline `[^N]` ref rule. Real claim [VERIFIABLE][^1].\n\n[^1]: [A](https://a).\n"
        assert check_doc_citation_integrity(body) == []

    def test_does_not_require_a_provenance_ledger(self):
        # Integrity-only: a fully clean doc validates from text alone (no ledger, no NLI).
        body = "Claim [VERIFIABLE][^1] and [VERIFIABLE][^2].\n\n[^1]: [A](https://a).\n[^2]: [B](https://b).\n"
        assert check_doc_citation_integrity(body) == []

    def test_local_path_line_inline_citation_satisfies_verifiable_claim(self):
        body = (
            "Checks provenance [VERIFIABLE] scripts/delegation_provenance_validate.py:66-69.\n"
            "Other claim [VERIFIABLE][^1].\n\n"
            "[^1]: [A](https://a).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_backticked_local_path_line_inline_citation_satisfies_verifiable_claim(self):
        body = (
            "Checks provenance [VERIFIABLE] `scripts/delegation_provenance_validate.py:66-69`.\n"
            "Other claim [VERIFIABLE][^1].\n\n"
            "[^1]: [A](https://a).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_local_path_line_in_footnote_def_satisfies_def_and_verifiable_claim(self):
        body = (
            "Checks provenance [VERIFIABLE][^1].\n\n"
            "[^1]: `scripts/delegation_provenance_validate.py:66-69` checks provenance.\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_non_path_colon_number_is_still_flagged(self):
        body = "Claim [VERIFIABLE] section:12[^1].\n\n[^1]: Meeting notes 12:30.\n"
        issues = check_doc_citation_integrity(body)
        assert any("footnote def [^1] has no URL or DOI" in i for i in issues)
        assert any("no source URL" in i for i in issues)

    def test_methodology_prose_mentioning_verifiable_tag_is_not_flagged(self):
        body = (
            "- Re-fetch every source used for a new [VERIFIABLE] claim.\n"
            "- No new [VERIFIABLE] claim without a URL fetched this session.\n"
            '- Avoid bare "[VERIFIABLE]" tags in methodology notes.\n'
            "Real backed claim [VERIFIABLE][^1].\n\n"
            "[^1]: [A](https://a).\n"
        )
        assert check_doc_citation_integrity(body) == []

    def test_real_urlless_verifiable_claim_alongside_methodology_mention_is_still_flagged(self):
        body = (
            "Every [VERIFIABLE] claim needs a source; ACME launched in 2025 [VERIFIABLE].\n"
            "Real backed claim [VERIFIABLE][^1].\n\n"
            "[^1]: [A](https://a).\n"
        )
        issues = check_doc_citation_integrity(body)
        assert any("no source URL" in i for i in issues)


class TestValidateDocIntegration:
    def test_validate_one_reports_orphan_as_error(self, tmp_path):
        from aido.cli_doc_contract import _validate_one

        doc = tmp_path / "p.md"
        doc.write_text(
            "---\n"
            "title: T\n"
            "category: plan\n"
            'template_version: "plan-1.0.0"\n'
            "---\n\n"
            '<!-- doc:region name="overview" kind="replaceable" -->\n\n'
            "# T\n\nClaim [VERIFIABLE][^9].\n\n## Sources\n\n[^1]: [A](https://a).\n\n"
            '<!-- /doc:region name="overview" -->\n\n'
            '<!-- doc:region name="decisions" kind="replaceable" -->\n\n'
            '<!-- /doc:region name="decisions" -->\n\n'
            '<!-- doc:region name="task_breakdown" kind="replaceable" -->\n\n'
            '<!-- /doc:region name="task_breakdown" -->\n\n'
            '<!-- doc:region name="feedback_rounds" kind="append_only" -->\n\n'
            '<!-- /doc:region name="feedback_rounds" -->\n\n'
            '<!-- doc:region name="approval_log" kind="append_only" -->\n\n'
            '<!-- /doc:region name="approval_log" -->\n',
            encoding="utf-8",
        )
        findings = _validate_one(doc, prior_content=None)
        errs = [f for f in findings if f.severity == "ERROR"]
        assert any("CitationIntegrity" in f.message and "[^9]" in f.message for f in errs)
