"""TASK-0 T-8: unfetchable-URL classification + belt-and-suspenders tagging.

Covers the pure ``classify_url`` decision (transient/dead/paywalled/hallucinated
on planted 404/403/NXDOMAIN/timeout) and the ``classify_and_tag_node`` that
applies the tag + keep/downgrade and records each in ``citation_downgrades``.
Every test fails if the classifier/node body is replaced with ``pass``.
"""

from __future__ import annotations

from unittest.mock import patch

from aido.nodes.citation_enforcement import apply_tag, classify_and_tag_node
from aido.research.citation_classify import (
    CLASS_DEAD,
    CLASS_HALLUCINATED,
    CLASS_PAYWALLED,
    CLASS_TRANSIENT,
    TAG_DEAD,
    TAG_HALLUCINATED,
    TAG_PAYWALLED,
    TAG_TRANSIENT,
    classify_url,
)
from aido.research.provenance_validate_url import ERR_DNS, ERR_TIMEOUT

# ---------------------------------------------------------------------------
# Pure classification
# ---------------------------------------------------------------------------


class TestClassifyUrl:
    def test_404_is_dead_and_downgrades(self):
        v = classify_url(404)
        assert v["classification"] == CLASS_DEAD
        assert v["tag"] == TAG_DEAD
        assert v["downgrade"] is True

    def test_410_is_dead(self):
        assert classify_url(410)["classification"] == CLASS_DEAD

    def test_403_is_paywalled_and_keeps(self):
        v = classify_url(403)
        assert v["classification"] == CLASS_PAYWALLED
        assert v["tag"] == TAG_PAYWALLED
        assert v["downgrade"] is False

    def test_401_is_paywalled(self):
        assert classify_url(401)["classification"] == CLASS_PAYWALLED

    def test_nxdomain_is_hallucinated_and_downgrades(self):
        v = classify_url(0, ERR_DNS)
        assert v["classification"] == CLASS_HALLUCINATED
        assert v["tag"] == TAG_HALLUCINATED
        assert v["downgrade"] is True

    def test_timeout_is_transient_and_keeps(self):
        v = classify_url(0, ERR_TIMEOUT)
        assert v["classification"] == CLASS_TRANSIENT
        assert v["tag"] == TAG_TRANSIENT
        assert v["downgrade"] is False

    def test_5xx_is_transient(self):
        assert classify_url(503)["classification"] == CLASS_TRANSIENT

    def test_unknown_status_is_conservative_transient(self):
        # Never downgrade a possibly-real source on an unknown signal.
        v = classify_url(0, "")
        assert v["downgrade"] is False


# ---------------------------------------------------------------------------
# apply_tag — pure body mutation
# ---------------------------------------------------------------------------


class TestApplyTag:
    def test_downgrade_replaces_verifiable_fact(self):
        line = "- claim [VERIFIABLE] https://x"
        out = apply_tag(line, line, TAG_DEAD, downgrade=True)
        assert "[VERIFIABLE]" not in out
        assert TAG_DEAD in out

    def test_keep_appends_flag_and_retains_verifiable_fact(self):
        line = "- claim [VERIFIABLE] https://x"
        out = apply_tag(line, line, TAG_PAYWALLED, downgrade=False)
        assert "[VERIFIABLE]" in out
        assert TAG_PAYWALLED in out


# ---------------------------------------------------------------------------
# classify_and_tag_node
# ---------------------------------------------------------------------------


class TestClassifyAndTagNode:
    def test_dead_url_downgrades_and_records(self):
        url = "https://dead.example.com"
        line = f"- claim [VERIFIABLE] {url}"
        state = {
            "merged_report": line,
            "citation_violations": [
                {"claim": line, "footnote": "x", "issue_type": "unvalidated", "url": url}
            ],
            "validated_urls": {url: {"http_status": 404, "error_kind": ""}},
        }
        out = classify_and_tag_node(state)
        assert "[VERIFIABLE]" not in out["merged_report"]
        assert TAG_DEAD in out["merged_report"]
        assert out["citation_enforcement_complete"] is True
        downgrades = out["citation_downgrades"]
        assert len(downgrades) == 1
        assert downgrades[0]["downgrade"] is True
        assert downgrades[0]["classification"] == CLASS_DEAD

    def test_paywalled_url_keeps_verifiable_fact(self):
        url = "https://paywall.example.com"
        line = f"- claim [VERIFIABLE] {url}"
        state = {
            "merged_report": line,
            "citation_violations": [
                {"claim": line, "footnote": "x", "issue_type": "unvalidated", "url": url}
            ],
            "validated_urls": {url: {"http_status": 403, "error_kind": ""}},
        }
        out = classify_and_tag_node(state)
        assert "[VERIFIABLE]" in out["merged_report"]
        assert TAG_PAYWALLED in out["merged_report"]
        assert out["citation_downgrades"][0]["downgrade"] is False

    def test_missing_url_violation_is_hallucinated(self):
        line = "- fabricated claim [VERIFIABLE]"
        state = {
            "merged_report": line,
            "citation_violations": [
                {"claim": line, "footnote": "x", "issue_type": "missing_url", "url": ""}
            ],
            "validated_urls": {},
        }
        out = classify_and_tag_node(state)
        assert out["citation_downgrades"][0]["classification"] == CLASS_HALLUCINATED
        assert TAG_HALLUCINATED in out["merged_report"]

    def test_revalidates_url_absent_from_validated_cache(self):
        url = "https://example.com/recheck"
        line = f"- claim [VERIFIABLE] {url}"
        state = {
            "merged_report": line,
            "citation_violations": [
                {"claim": line, "footnote": "x", "issue_type": "not_in_provenance", "url": url}
            ],
            "validated_urls": {},  # not cached → node must validate
        }
        with patch(
            "aido.nodes.citation_enforcement.validate_url_live",
            return_value={"http_status": 404, "error_kind": ""},
        ) as vmock:
            out = classify_and_tag_node(state)
        vmock.assert_called_once()
        assert out["citation_downgrades"][0]["classification"] == CLASS_DEAD
