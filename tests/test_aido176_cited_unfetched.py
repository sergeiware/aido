"""TASK-0 T-05: cited-but-unfetched safety net (Defect E).

Derived from the T-05 ACs + D-5. Generalizes Defect C's "absent ≠ false" to the
fresh-run path: a real, cited URL absent from the ledger must never be auto-dropped
to [NO SOURCE]. A live-but-unfetched URL holds [HEURISTIC] + flag; a URL whose
fetch/validation ERRORED gets a distinct, loudly-logged [SOURCE UNVERIFIED — fetch
error] tag. Genuinely dead/NXDOMAIN URLs still downgrade as today.
"""

from __future__ import annotations

import structlog

from aido.nodes.citation_enforcement import (
    ISSUE_NOT_IN_PROVENANCE,
    classify_and_tag_node,
)
from aido.nodes.round_synthesis import _SYNTHESIS_SYSTEM
from aido.research.citation_classify import (
    CLASS_CITED_UNFETCHED,
    CLASS_DEAD,
    CLASS_FETCH_ERROR,
    CLASS_HALLUCINATED,
    TAG_FETCH_ERROR,
    classify_cited_unfetched,
)
from aido.research.provenance_validate_url import ERR_CONNECT, ERR_DNS, ERR_TIMEOUT


class TestClassifyCitedUnfetched:
    """T-05 AC #1/#3: the pure classifier distinguishes unfetched / fetch-error / dead."""

    def test_live_2xx_no_error_is_cited_unfetched_heuristic(self):
        v = classify_cited_unfetched(200, "")
        assert v["classification"] == CLASS_CITED_UNFETCHED
        assert v["tag"] == "[HEURISTIC]"
        assert v["fetch_error"] is False

    def test_timeout_is_fetch_error(self):
        v = classify_cited_unfetched(0, ERR_TIMEOUT)
        assert v["classification"] == CLASS_FETCH_ERROR
        assert v["tag"] == TAG_FETCH_ERROR
        assert v["fetch_error"] is True

    def test_connect_error_is_fetch_error(self):
        assert classify_cited_unfetched(0, ERR_CONNECT)["classification"] == CLASS_FETCH_ERROR

    def test_server_error_is_fetch_error(self):
        assert classify_cited_unfetched(503, "")["classification"] == CLASS_FETCH_ERROR

    def test_dead_404_defers_to_dead_downgrade(self):
        # Failure path / no regression: a genuinely dead URL still classifies dead.
        v = classify_cited_unfetched(404, "")
        assert v["classification"] == CLASS_DEAD
        assert v["downgrade"] is True
        assert v["fetch_error"] is False

    def test_nxdomain_defers_to_hallucinated(self):
        v = classify_cited_unfetched(0, ERR_DNS)
        assert v["classification"] == CLASS_HALLUCINATED
        assert v["downgrade"] is True

    def test_fetch_error_tag_distinct_from_dead_and_hallucinated(self):
        from aido.research.citation_classify import TAG_DEAD, TAG_HALLUCINATED

        assert TAG_FETCH_ERROR not in (TAG_DEAD, TAG_HALLUCINATED)


class TestClassifyAndTagNode:
    """T-05 AC #2/#3: node routes a not-in-provenance [VERIFIABLE] per D-5, never [NO SOURCE]."""

    def _state(self, url, validated_rec):
        claim = f"[VERIFIABLE] The refusal mechanism is documented ([source]({url}))"
        return {
            "merged_report": f"## Findings\n{claim}\n",
            "citation_violations": [
                {
                    "claim": claim,
                    "footnote": "src",
                    "issue_type": ISSUE_NOT_IN_PROVENANCE,
                    "url": url,
                }
            ],
            "validated_urls": {url: validated_rec},
            "research_config": {},
        }, claim

    def test_live_unfetched_holds_heuristic_not_no_source(self):
        url = "https://example.com/live"
        state, _claim = self._state(
            url, {"http_status": 200, "error_kind": "", "validated_live": True}
        )
        out = classify_and_tag_node(state)
        body = out["merged_report"]
        assert "[HEURISTIC]" in body
        assert "[NO SOURCE]" not in body
        assert out["citation_downgrades"][0]["classification"] == CLASS_CITED_UNFETCHED

    def test_fetch_error_gets_distinct_tag_and_loud_log(self):
        url = "https://example.com/timeout"
        state, _claim = self._state(
            url, {"http_status": 0, "error_kind": ERR_TIMEOUT, "validated_live": False}
        )
        with structlog.testing.capture_logs() as cap:
            out = classify_and_tag_node(state)
        body = out["merged_report"]
        assert TAG_FETCH_ERROR in body
        assert "[NO SOURCE]" not in body
        loud = [e for e in cap if e["event"] == "citation_fetch_error"]
        assert len(loud) == 1
        assert loud[0]["log_level"] == "error"
        assert out["citation_downgrades"][0]["classification"] == CLASS_FETCH_ERROR

    def test_dead_url_still_downgrades_no_regression(self):
        # Failure path: a dead 404 not-in-provenance URL still downgrades (dead tag).
        url = "https://example.com/gone"
        state, _claim = self._state(
            url, {"http_status": 404, "error_kind": "", "validated_live": False}
        )
        out = classify_and_tag_node(state)
        assert out["citation_downgrades"][0]["classification"] == CLASS_DEAD
        assert out["citation_downgrades"][0]["downgrade"] is True


class TestSynthesisHonestyMirror:
    """T-05 AC #4: round_synthesis framing distinguishes ledger-absence from no-source."""

    def test_synthesis_system_distinguishes_absent_from_no_source(self):
        text = _SYNTHESIS_SYSTEM.lower()
        assert "not in the ledger" in text or "absent from the ledger" in text
        assert "does not mean" in text or "not the same as" in text
