"""TASK-0 T-04: feed decoupled web-search results into the provenance ledger (Defect E).

Derived from the T-04 ACs. A decoupled ``web_search`` (TASK-0 ``web_search_model``
≠ reasoning model) returns a text summary with inline URLs that were dropped on the
floor — so real, cited sources never reached the provenance ledger and honest
``[VERIFIABLE]`` claims got stripped. T-04 extracts those URLs from the summary and
feeds the SAME ``surfaced_search_urls`` channel TASK-0 built for native search,
plus splits the back-fill cap so a normal run fetches ALL surfaced URLs (with a loud
extreme-runaway ceiling).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import structlog

from aido.nodes.provenance import provenance_fetch_node
from aido.nodes.researcher import _handle_tool_calls
from aido.research_config import ProvenanceConfig


def _block(btype, **kw):
    b = MagicMock()
    b.type = btype
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def _response(blocks):
    r = MagicMock()
    r.content = blocks
    return r


def _fetch_result(url):
    return SimpleNamespace(
        text=f"body of {url}",
        title=f"title {url}",
        extractor_name="trafilatura",
        extraction_ok=True,
        failure_reason="",
    )


class TestDecoupledSearchSurfacing:
    """T-04 AC #1: decoupled web_search URLs are extracted into the surfaced accumulator."""

    _SUMMARY = (
        "Here is a summary. XSTest is described at https://example.com/xstest and the "
        "FalseReject benchmark at https://example.org/falsereject (both peer-reviewed)."
    )

    def test_decoupled_web_search_urls_appended_to_surfaced(self):
        block = _block("tool_use", name="web_search", id="s1", input={"query": "xstest"})
        surfaced: list[dict] = []
        with patch("aido.nodes.researcher.execute_web_search", return_value=self._SUMMARY):
            _handle_tool_calls(_response([block]), {}, surfaced=surfaced)
        urls = [e["url"] for e in surfaced]
        assert "https://example.com/xstest" in urls
        assert "https://example.org/falsereject" in urls
        assert all("title" in e for e in surfaced)

    def test_web_fetch_does_not_populate_surfaced(self):
        # Failure path: a web_fetch (not web_search) appends nothing to surfaced.
        block = _block("tool_use", name="web_fetch", id="f1", input={"url": "https://a.com"})
        surfaced: list[dict] = []
        with patch(
            "aido.nodes.researcher._fetch_url_capture",
            return_value=("text", {"url": "https://a.com", "char_count": 4, "extraction_ok": True}),
        ):
            _handle_tool_calls(_response([block]), {}, surfaced=surfaced)
        assert surfaced == []

    def test_trailing_sentence_punctuation_stripped(self):
        # A URL ending a prose sentence must not carry the trailing '.'/','/';' — a
        # malformed URL would fail to fetch and never reach the ledger.
        from aido.nodes.researcher import _extract_summary_urls

        summary = "See https://example.com/a. Also https://example.org/b, and https://x.io/c; done."
        urls = [e["url"] for e in _extract_summary_urls(summary)]
        assert urls == ["https://example.com/a", "https://example.org/b", "https://x.io/c"]

    def test_surfaced_none_is_safe(self):
        # Failure path: surfaced=None (default) must not raise on a web_search block.
        block = _block("tool_use", name="web_search", id="s2", input={"query": "q"})
        with patch("aido.nodes.researcher.execute_web_search", return_value=self._SUMMARY):
            out = _handle_tool_calls(_response([block]), {})
        assert len(out) == 1  # tool_result still produced


class TestBackfillCap:
    """T-04 AC #3/#4: dedicated back-fill cap fetches ALL surfaced URLs; extreme ceiling warns."""

    def test_default_backfill_cap_far_above_max_claims(self):
        cfg = ProvenanceConfig()
        assert cfg.max_backfill_urls > cfg.max_claims

    def _state(self, urls, cap):
        return {
            "surfaced_search_urls": [{"url": u} for u in urls],
            "fetched_sources": [],
            "research_config": {
                "provenance": {"max_backfill_urls": cap},
                "citation_enforcement": {"validate_urls": False},
            },
        }

    def test_normal_run_fetches_all_surfaced_urls(self):
        urls = [f"https://s{i}.com" for i in range(5)]
        with patch(
            "aido.research.web_fetch.fetch_and_extract_doc",
            side_effect=lambda url, _cfg: _fetch_result(url),
        ):
            out = provenance_fetch_node(self._state(urls, cap=200))
        fetched_urls = {s["url"] for s in out["fetched_sources"]}
        assert fetched_urls == set(urls)

    def test_extreme_ceiling_warns_loudly_and_caps(self):
        urls = [f"https://s{i}.com" for i in range(5)]
        with (
            patch(
                "aido.research.web_fetch.fetch_and_extract_doc",
                side_effect=lambda url, _cfg: _fetch_result(url),
            ),
            structlog.testing.capture_logs() as cap,
        ):
            out = provenance_fetch_node(self._state(urls, cap=2))
        assert len(out["fetched_sources"]) == 2  # capped
        warns = [e for e in cap if e["event"] == "provenance_backfill_cap_exceeded"]
        assert len(warns) == 1
        assert warns[0]["log_level"] in ("warning", "error")

    def test_no_surfaced_urls_no_fetches(self):
        # Failure path: nothing surfaced → no fetch, no warn, no fetched_sources.
        with structlog.testing.capture_logs() as cap:
            out = provenance_fetch_node(self._state([], cap=200))
        assert "fetched_sources" not in out
        assert not [e for e in cap if e["event"] == "provenance_backfill_cap_exceeded"]


class TestDecoupledToLedgerIntegration:
    """T-04 AC #5: N decoupled-surfaced URLs land ≈N distinct URLs in the fetch path (mocked)."""

    def test_decoupled_urls_reach_fetched_sources(self):
        summary = " ".join(f"see https://cite{i}.org/p" for i in range(6))
        block = _block("tool_use", name="web_search", id="s1", input={"query": "q"})
        surfaced: list[dict] = []
        with patch("aido.nodes.researcher.execute_web_search", return_value=summary):
            _handle_tool_calls(_response([block]), {}, surfaced=surfaced)

        state = {
            "surfaced_search_urls": surfaced,
            "fetched_sources": [],
            "research_config": {
                "provenance": {"max_backfill_urls": 200},
                "citation_enforcement": {"validate_urls": False},
            },
        }
        with patch(
            "aido.research.web_fetch.fetch_and_extract_doc",
            side_effect=lambda url, _cfg: _fetch_result(url),
        ):
            out = provenance_fetch_node(state)
        assert len({s["url"] for s in out["fetched_sources"]}) == 6
