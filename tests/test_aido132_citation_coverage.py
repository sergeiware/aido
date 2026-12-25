"""TASK-0 T-1/T-3/T-6: citation coverage, URL live-validation, fetch coverage.

Tests the deterministic ``check_citations`` violation detector (the T-7 guarantee),
``validate_url_live`` (T-3), and ``provenance_fetch_node`` (T-3 fetch coverage).
The smoke regression (T-6) asserts the historical 7/21 URL-coverage pattern is
flagged by the coverage guard.

Every test fails if the function body under test is replaced with ``pass``.
"""

from __future__ import annotations

from unittest.mock import patch

from aido.nodes.citation_enforcement import (
    ISSUE_MISSING_URL,
    ISSUE_NOT_IN_PROVENANCE,
    ISSUE_UNVALIDATED,
    check_citations,
)
from aido.research.provenance_validate_url import (
    ERR_DNS,
    ERR_TIMEOUT,
    validate_url_live,
)


def _validated(url: str, live: bool = True) -> dict:
    return {url: {"validated_live": live, "http_status": 200 if live else 0}}


def _ledger(url: str) -> list:
    return [{"source_url": url, "claim": "x", "verdict": "SUPPORTED"}]


# ---------------------------------------------------------------------------
# check_citations — the deterministic guarantee
# ---------------------------------------------------------------------------


class TestCheckCitations:
    def test_clean_when_url_present_in_provenance_and_validated(self):
        url = "https://example.com/a"
        body = f"- The sky is blue [VERIFIABLE] {url}"
        assert check_citations(body, _ledger(url), _validated(url)) == []

    def test_missing_url_is_a_violation(self):
        body = "- The sky is blue [VERIFIABLE]"
        violations = check_citations(body, [], {})
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_MISSING_URL

    def test_url_not_in_provenance_is_a_violation(self):
        url = "https://example.com/x"
        body = f"- Claim [VERIFIABLE] {url}"
        violations = check_citations(body, [], _validated(url))
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_NOT_IN_PROVENANCE
        assert violations[0]["url"] == url

    def test_url_in_provenance_but_not_validated_live_is_a_violation(self):
        url = "https://example.com/y"
        body = f"- Claim [VERIFIABLE] {url}"
        violations = check_citations(body, _ledger(url), _validated(url, live=False))
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_UNVALIDATED

    def test_footnote_reference_resolves_to_def_url(self):
        url = "https://example.com/fn"
        body = f"- Claim [VERIFIABLE][^1]\n\n[^1]: Title {url}"
        # URL via footnote def, in provenance + validated → clean.
        assert check_citations(body, _ledger(url), _validated(url)) == []

    def test_non_verifiable_fact_lines_are_ignored(self):
        body = "- A heuristic [HEURISTIC]\n- An inference [INFERENCE]"
        assert check_citations(body, [], {}) == []

    def test_empty_body_returns_no_violations(self):
        assert check_citations("", [], {}) == []

    def test_smoke_regression_seven_of_twentyone_pattern_flagged(self):
        # T-6: the historical regression — 21 [VERIFIABLE] claims, only 7
        # backed by validated provenance URLs. The guard must flag the 14 unbacked.
        backed = [f"https://example.com/s{i}" for i in range(7)]
        ledger = [
            {"source_url": u, "claim": f"c{i}", "verdict": "SUPPORTED"}
            for i, u in enumerate(backed)
        ]
        validated = {u: {"validated_live": True, "http_status": 200} for u in backed}
        lines = [f"- Backed claim {i} [VERIFIABLE] {backed[i]}" for i in range(7)]
        lines += [f"- Unbacked claim {i} [VERIFIABLE]" for i in range(14)]
        body = "\n".join(lines)
        violations = check_citations(body, ledger, validated)
        assert len(violations) == 14  # exactly the unbacked claims
        coverage = (21 - len(violations)) / 21
        assert coverage < 0.40  # 7/21 ≈ 0.33 fails any reasonable threshold


# ---------------------------------------------------------------------------
# validate_url_live (T-3) — mocked httpx
# ---------------------------------------------------------------------------


class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code


class _Client:
    def __init__(self, *, head_status=None, get_status=None, raises=None):
        self._head_status = head_status
        self._get_status = get_status
        self._raises = raises

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def head(self, url):
        if self._head_status is None:
            raise RuntimeError("HEAD unsupported")
        return _Resp(self._head_status)

    def get(self, url):
        if self._raises is not None:
            raise self._raises
        return _Resp(self._get_status if self._get_status is not None else 200)


class TestValidateUrlLive:
    def test_live_on_200(self):
        with patch("httpx.Client", lambda **k: _Client(head_status=200)):
            rec = validate_url_live("https://example.com")
        assert rec["validated_live"] is True
        assert rec["http_status"] == 200

    def test_head_405_retries_get(self):
        with patch("httpx.Client", lambda **k: _Client(head_status=405, get_status=200)):
            rec = validate_url_live("https://example.com")
        assert rec["validated_live"] is True

    def test_404_not_live(self):
        with patch("httpx.Client", lambda **k: _Client(head_status=404)):
            rec = validate_url_live("https://example.com/missing")
        assert rec["validated_live"] is False
        assert rec["http_status"] == 404

    def test_malformed_url_marked_dns(self):
        rec = validate_url_live("not-a-url")
        assert rec["validated_live"] is False
        assert rec["error_kind"] == ERR_DNS

    def test_timeout_recorded_as_transient_kind(self):
        import httpx

        exc = httpx.TimeoutException("timed out")
        with patch("httpx.Client", lambda **k: _Client(head_status=None, raises=exc)):
            rec = validate_url_live("https://slow.example.com")
        assert rec["validated_live"] is False
        assert rec["error_kind"] == ERR_TIMEOUT

    def test_never_raises_on_arbitrary_error(self):
        with patch(
            "httpx.Client", lambda **k: _Client(head_status=None, raises=ValueError("boom"))
        ):
            rec = validate_url_live("https://example.com")
        assert rec["validated_live"] is False  # recorded, not raised


# ---------------------------------------------------------------------------
# provenance_fetch_node (T-3) — fetch coverage
# ---------------------------------------------------------------------------


class _FetchResult:
    def __init__(self, text="content", ok=True):
        self.text = text
        self.title = "T"
        self.extractor_name = "trafilatura"
        self.extraction_ok = ok
        self.failure_reason = ""


class TestProvenanceFetchNode:
    def test_smoke_mode_is_noop(self):
        from aido.nodes.provenance import provenance_fetch_node

        assert provenance_fetch_node({"smoke_mode": True}) == {}

    def test_fetches_surfaced_urls_not_already_fetched(self):
        from aido.nodes.provenance import provenance_fetch_node

        url = "https://example.com/surfaced"
        state = {
            "merged_report": f"A claim citing {url} here.",
            "fetched_sources": [],
            "research_config": {},
        }
        with (
            patch(
                "aido.research.web_fetch.fetch_and_extract_doc",
                return_value=_FetchResult(),
            ),
            patch(
                "aido.research.provenance_validate_url.validate_url_live",
                return_value={"url": url, "validated_live": True, "http_status": 200},
            ),
        ):
            out = provenance_fetch_node(state)
        assert any(s["url"] == url for s in out.get("fetched_sources", []))
        assert url in out.get("validated_urls", {})

    def test_skips_already_fetched_urls(self):
        from aido.nodes.provenance import provenance_fetch_node

        url = "https://example.com/already"
        state = {
            "merged_report": f"Claim {url} here.",
            "fetched_sources": [{"url": url, "extraction_ok": True}],
            "research_config": {},
        }
        with (
            patch("aido.research.web_fetch.fetch_and_extract_doc") as fetch_mock,
            patch(
                "aido.research.provenance_validate_url.validate_url_live",
                return_value={"url": url, "validated_live": True},
            ),
        ):
            out = provenance_fetch_node(state)
        fetch_mock.assert_not_called()  # already fetched → not re-fetched
        assert url in out.get("validated_urls", {})

    def test_disabled_provenance_is_noop(self):
        from aido.nodes.provenance import provenance_fetch_node

        out = provenance_fetch_node(
            {
                "merged_report": "x https://e.com",
                "research_config": {"provenance": {"enabled": False}},
            }
        )
        assert out == {}


# ---------------------------------------------------------------------------
# T-4: synthesis provenance block annotates validated-live
# ---------------------------------------------------------------------------


class TestSynthesisProvenanceBlock:
    def test_live_url_annotated(self):
        from aido.research.provenance import format_synthesis_provenance_block

        url = "https://example.com/live"
        ledger = [{"claim": "c", "source_url": url, "verbatim_quote": "q", "verdict": "SUPPORTED"}]
        block = format_synthesis_provenance_block(
            ledger, validated_urls={url: {"validated_live": True}}
        )
        assert "(live ✓)" in block

    def test_unvalidated_url_not_annotated_live(self):
        from aido.research.provenance import format_synthesis_provenance_block

        url = "https://example.com/dead"
        ledger = [{"claim": "c", "source_url": url, "verbatim_quote": "q", "verdict": "SUPPORTED"}]
        block = format_synthesis_provenance_block(
            ledger, validated_urls={url: {"validated_live": False}}
        )
        # The header explains the marker; the *entry* line for an unvalidated URL
        # must not carry it.
        entry_line = next(line for line in block.splitlines() if url in line)
        assert "(live ✓)" not in entry_line
