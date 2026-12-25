"""TASK-0: reconcile footnote URLs from provenance and reject bare-domain [VERIFIABLE] URLs."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import structlog

from aido.nodes.citation_enforcement import (
    CITATION_REPAIR_MAX_ATTEMPTS,
    ISSUE_BARE_OR_PLACEHOLDER_URL,
    check_citations,
    citation_enforcement_gate,
    classify_and_tag_node,
    is_bare_or_placeholder_url,
    reconcile_footnote_urls,
    resolve_citations_node,
)
from aido.nodes.citation_format import citation_format_node
from aido.research.citation_classify import (
    CLASS_BARE_OR_PLACEHOLDER,
    TAG_BARE_OR_PLACEHOLDER,
)

_CANONICAL_GH_URL = "https://github.com/anthropics/claude-code/issues/23792"
_OTHER_GH_URL = "https://github.com/anthropics/claude-code/issues/99999"


class TestIsBareOrPlaceholderUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "",
            "   ",
            "not-a-url",
            "https://github.com",
            "https://github.com/",
            "http://docs.anthropic.com/",
            "https://example.com/",
            "https://github.com/anthropics/...",
            "https://github.com/<org>/<repo>",
            "https://github.com/{org}/{repo}",
            "https://your-domain.com/some/page",
            "https://docs.example.com/TODO",
            "https://docs.example.com/TBD/report",
            "https://docs.example.com/placeholder",
        ],
    )
    def test_detects_bare_and_placeholder_urls(self, url: str) -> None:
        assert is_bare_or_placeholder_url(url) is True

    @pytest.mark.parametrize(
        "url",
        [
            _CANONICAL_GH_URL,
            "https://example.com/a",
            "https://docs.langchain.com/langsmith/threads",
            "https://openreview.net/forum?id=AbC123",
            "https://arxiv.org/abs/2307.03172",
            "https://example.com/?q=1",
        ],
    )
    def test_accepts_specific_canonical_urls(self, url: str) -> None:
        assert is_bare_or_placeholder_url(url) is False


class TestReconcileFootnoteUrls:
    def test_overwrites_bare_domain_footnote_from_provenance_ledger(self) -> None:
        body = (
            "GitHub issue #23792 documents the refusal behavior [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: GitHub. (2026). [Issue #23792](https://github.com/). Claude Code tracker.\n"
        )
        ledger = [
            {
                "claim": "GitHub issue #23792 documents the refusal behavior",
                "source_url": _CANONICAL_GH_URL,
                "verbatim_quote": "refusal behavior observed",
                "verdict": "SUPPORTED",
            }
        ]
        validated = {_CANONICAL_GH_URL: {"validated_live": True, "http_status": 200}}
        out = reconcile_footnote_urls(body, ledger, validated_urls=validated)
        assert _CANONICAL_GH_URL in out
        assert "https://github.com/)" not in out
        assert "[Issue #23792]" in out
        assert "Claude Code tracker." in out

    def test_reconciles_from_fetched_sources_when_single_same_host_candidate(self) -> None:
        body = (
            "The upstream tracker reported a regression [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: Upstream tracker. https://github.com/.\n"
        )
        fetched = [
            {
                "url": _CANONICAL_GH_URL,
                "title": "Issue 23792",
                "text": "Upstream tracker reported a regression",
                "extraction_ok": True,
            }
        ]
        validated = {_CANONICAL_GH_URL: {"validated_live": True, "http_status": 200}}
        out = reconcile_footnote_urls(body, [], fetched_sources=fetched, validated_urls=validated)
        assert f"{_CANONICAL_GH_URL}." in out
        assert "https://github.com/." not in out

    def test_reconciles_placeholder_url_via_supported_ledger_claim(self) -> None:
        body = (
            "GitHub issue #23792 documents the refusal behavior [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: [Issue #23792](https://placeholder.com/TBD).\n"
        )
        ledger = [
            {
                "claim": "GitHub issue #23792 documents the refusal behavior",
                "source_url": _CANONICAL_GH_URL,
                "verdict": "SUPPORTED",
            }
        ]
        out = reconcile_footnote_urls(body, ledger)
        assert _CANONICAL_GH_URL in out
        assert "placeholder.com" not in out

    def test_disambiguates_multiple_same_host_candidates_by_identifier_token(self) -> None:
        body = (
            "Issue #23792 was validated live in session [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: [GitHub Issue #23792](https://github.com/).\n"
        )
        fetched = [
            {
                "url": _OTHER_GH_URL,
                "title": "Unrelated issue 99999",
                "text": "Something unrelated",
                "extraction_ok": True,
            },
            {
                "url": _CANONICAL_GH_URL,
                "title": "Issue 23792",
                "text": "Validated live in session",
                "extraction_ok": True,
            },
        ]
        out = reconcile_footnote_urls(body, [], fetched_sources=fetched)
        assert _CANONICAL_GH_URL in out
        assert _OTHER_GH_URL not in out

    def test_does_not_guess_when_multiple_same_host_candidates_tie(self) -> None:
        body = (
            "Some generic finding [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: [Source](https://github.com/).\n"
        )
        fetched = [
            {"url": _CANONICAL_GH_URL, "title": "A", "text": "alpha", "extraction_ok": True},
            {"url": _OTHER_GH_URL, "title": "B", "text": "beta", "extraction_ok": True},
        ]
        out = reconcile_footnote_urls(body, [], fetched_sources=fetched)
        assert out == body

    def test_citation_format_node_reconciles_bare_footnote_before_gate(self) -> None:
        body = (
            "GitHub issue #23792 documents the refusal behavior [VERIFIABLE][^1].\n"
            "\n"
            "## Sources\n"
            "\n"
            "[^1]: [Issue #23792](https://github.com/).\n"
        )
        state = {
            "merged_report": body,
            "provenance_ledger": [
                {
                    "claim": "GitHub issue #23792 documents the refusal behavior",
                    "source_url": _CANONICAL_GH_URL,
                    "verdict": "SUPPORTED",
                }
            ],
            "validated_urls": {_CANONICAL_GH_URL: {"validated_live": True, "http_status": 200}},
        }
        formatted = citation_format_node(state)
        assert _CANONICAL_GH_URL in formatted["merged_report"]
        state.update(formatted)
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "commit_report"
        assert cmd.update["citation_enforcement_complete"] is True


class TestBareDomainHardEnforcement:
    def test_check_citations_flags_bare_domain_even_if_present_in_ledger_and_validated(
        self,
    ) -> None:
        bare = "https://github.com/"
        body = f"Claim [VERIFIABLE][^1].\n\n## Sources\n\n[^1]: [GitHub]({bare}).\n"
        ledger = [{"source_url": bare, "claim": "Claim", "verdict": "SUPPORTED"}]
        validated = {bare: {"validated_live": True, "http_status": 200}}
        violations = check_citations(body, ledger, validated)
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_BARE_OR_PLACEHOLDER_URL
        assert violations[0]["url"] == bare

    def test_resolve_reconciles_bare_url_from_provenance_without_fetching_bare_host(
        self,
    ) -> None:
        bare = "https://github.com/"
        claim_line = "Issue #23792 reported the outage [VERIFIABLE][^1]."
        body = f"{claim_line}\n\n## Sources\n\n[^1]: [Issue #23792]({bare}).\n"
        state = {
            "merged_report": body,
            "provenance_ledger": [
                {
                    "claim": "Issue #23792 reported the outage",
                    "source_url": _CANONICAL_GH_URL,
                    "verdict": "SUPPORTED",
                }
            ],
            "validated_urls": {_CANONICAL_GH_URL: {"validated_live": True, "http_status": 200}},
            "citation_violations": [
                {
                    "claim": claim_line,
                    "footnote": "[^1]",
                    "issue_type": ISSUE_BARE_OR_PLACEHOLDER_URL,
                    "url": bare,
                }
            ],
            "citation_repair_attempts": 0,
        }
        with (
            patch("aido.research.web_fetch.fetch_and_extract_doc") as fetch_mock,
            patch("aido.nodes.citation_enforcement.validate_url_live") as validate_mock,
        ):
            out = resolve_citations_node(state)
        fetch_mock.assert_not_called()
        validate_mock.assert_not_called()
        assert _CANONICAL_GH_URL in out["merged_report"]
        assert f"({bare})" not in out["merged_report"]

    def test_resolve_refuses_to_fetch_or_bless_unresolvable_bare_domain(self) -> None:
        bare = "https://github.com/"
        claim_line = "Unbacked claim [VERIFIABLE][^1]."
        body = f"{claim_line}\n\n## Sources\n\n[^1]: [GitHub]({bare}).\n"
        state = {
            "merged_report": body,
            "provenance_ledger": [],
            "fetched_sources": [],
            "validated_urls": {},
            "citation_violations": [
                {
                    "claim": claim_line,
                    "footnote": "[^1]",
                    "issue_type": ISSUE_BARE_OR_PLACEHOLDER_URL,
                    "url": bare,
                }
            ],
            "citation_repair_attempts": 0,
        }
        with (
            patch("aido.research.web_fetch.fetch_and_extract_doc") as fetch_mock,
            patch("aido.nodes.citation_enforcement.validate_url_live") as validate_mock,
        ):
            out = resolve_citations_node(state)
        fetch_mock.assert_not_called()
        validate_mock.assert_not_called()
        assert "provenance_ledger" not in out
        assert "validated_urls" not in out

    def test_unresolvable_bare_domain_downgrades_loudly_and_never_keeps_verifiable(
        self,
    ) -> None:
        bare = "https://github.com/"
        claim_line = "Unbacked claim [VERIFIABLE][^1]."
        body = f"{claim_line}\n\n## Sources\n\n[^1]: [GitHub]({bare}).\n"
        state = {
            "merged_report": body,
            "provenance_ledger": [],
            "fetched_sources": [],
            "validated_urls": {},
            "citation_repair_attempts": 0,
        }
        with (
            patch("aido.research.web_fetch.fetch_and_extract_doc") as fetch_mock,
            patch("aido.nodes.citation_enforcement.validate_url_live") as validate_mock,
            structlog.testing.capture_logs() as cap,
        ):
            goto = None
            for _ in range(CITATION_REPAIR_MAX_ATTEMPTS + 2):
                cmd = citation_enforcement_gate(state)
                goto = cmd.goto
                state.update(cmd.update)
                if goto == "resolve_citations":
                    state.update(resolve_citations_node(state))
                else:
                    break
            assert goto == "classify_and_tag"
            final = classify_and_tag_node(state)
        fetch_mock.assert_not_called()
        validate_mock.assert_not_called()
        assert "[VERIFIABLE]" not in final["merged_report"]
        assert TAG_BARE_OR_PLACEHOLDER in final["merged_report"]
        assert final["citation_downgrades"][0]["classification"] == CLASS_BARE_OR_PLACEHOLDER
        assert final["citation_downgrades"][0]["downgrade"] is True
        error_events = [e for e in cap if e["event"] == "citation_bare_or_placeholder_downgraded"]
        assert len(error_events) == 1
        assert error_events[0]["log_level"] == "error"
