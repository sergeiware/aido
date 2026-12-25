"""TASK-0 T-7: citation-enforcement gate + bounded self-healing loop.

Covers gate routing (clean → commit; violations → resolve; exhausted → classify),
smoke/disabled no-op, deterministic backfill, the targeted fetch-repair, and the
loop-termination guarantee (a permanently-unfetchable URL terminates within MAX
without an infinite loop). Every test fails if the node body is replaced with
``pass`` (asserts on routing + state mutation, never bare truthiness).
"""

from __future__ import annotations

from unittest.mock import patch

from aido.nodes.citation_enforcement import (
    CITATION_REPAIR_MAX_ATTEMPTS,
    backfill_url,
    citation_enforcement_gate,
    resolve_citations_node,
)


def _supported(url: str, claim: str = "the measured latency was 200ms") -> list:
    return [{"source_url": url, "claim": claim, "verdict": "SUPPORTED"}]


# ---------------------------------------------------------------------------
# Gate routing
# ---------------------------------------------------------------------------


class TestGateRouting:
    def test_clean_body_routes_to_commit(self):
        url = "https://example.com/a"
        state = {
            "merged_report": f"- claim [VERIFIABLE] {url}",
            "provenance_ledger": _supported(url),
            "validated_urls": {url: {"validated_live": True}},
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "commit_report"
        assert cmd.update["citation_enforcement_complete"] is True

    def test_violation_with_attempts_below_max_routes_to_resolve(self):
        state = {
            "merged_report": "- claim [VERIFIABLE]",  # missing url
            "provenance_ledger": [],
            "citation_repair_attempts": 0,
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "resolve_citations"
        assert len(cmd.update["citation_violations"]) == 1

    def test_violation_at_max_attempts_routes_to_classify(self):
        state = {
            "merged_report": "- claim [VERIFIABLE]",
            "provenance_ledger": [],
            "citation_repair_attempts": CITATION_REPAIR_MAX_ATTEMPTS,
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "classify_and_tag"

    def test_smoke_mode_is_noop_passthrough(self):
        cmd = citation_enforcement_gate({"smoke_mode": True, "merged_report": "x [VERIFIABLE]"})
        assert cmd.goto == "commit_report"

    def test_disabled_is_noop_passthrough(self):
        state = {
            "merged_report": "x [VERIFIABLE]",
            "research_config": {"citation_enforcement": {"enabled": False}},
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "commit_report"


# ---------------------------------------------------------------------------
# Deterministic backfill + resolve
# ---------------------------------------------------------------------------


class TestBackfill:
    def test_backfill_url_attaches_link(self):
        line = "- the sky is blue [VERIFIABLE]"
        out = backfill_url(f"intro\n{line}\noutro", line, "https://example.com/x")
        assert "https://example.com/x" in out
        assert out.count("[VERIFIABLE]") == 1  # not duplicated

    def test_backfill_noop_without_url(self):
        line = "- x [VERIFIABLE]"
        assert backfill_url(line, line, "") == line

    def test_resolve_backfills_from_ledger_match(self):
        claim_line = "- the measured latency was 200ms [VERIFIABLE]"
        url = "https://example.com/lat"
        state = {
            "merged_report": claim_line,
            "provenance_ledger": _supported(url),
            "citation_violations": [
                {"claim": claim_line, "footnote": "x", "issue_type": "missing_url", "url": ""}
            ],
            "citation_repair_attempts": 0,
        }
        out = resolve_citations_node(state)
        assert url in out["merged_report"]  # deterministic backfill landed
        assert out["citation_repair_attempts"] == 1

    def test_resolve_fetches_not_in_provenance_url(self):
        url = "https://example.com/new"
        claim_line = f"- claim [VERIFIABLE] {url}"
        state = {
            "merged_report": claim_line,
            "provenance_ledger": [],
            "citation_violations": [
                {
                    "claim": claim_line,
                    "footnote": "x",
                    "issue_type": "not_in_provenance",
                    "url": url,
                }
            ],
            "citation_repair_attempts": 0,
        }

        class _FR:
            text = "fetched content"
            title = "t"
            extractor_name = "trafilatura"
            extraction_ok = True
            failure_reason = ""

        with (
            patch("aido.research.web_fetch.fetch_and_extract_doc", return_value=_FR()),
            patch(
                "aido.nodes.citation_enforcement.validate_url_live",
                return_value={"url": url, "validated_live": True, "http_status": 200},
            ),
        ):
            out = resolve_citations_node(state)
        # The URL is now in the ledger (so the next gate pass sees it in-provenance).
        assert any(e["source_url"] == url for e in out.get("provenance_ledger", []))
        assert out["validated_urls"][url]["validated_live"] is True


# ---------------------------------------------------------------------------
# Loop-termination guarantee (no infinite loop)
# ---------------------------------------------------------------------------


class TestLoopTermination:
    def test_permanently_unfetchable_url_terminates_within_max(self):
        url = "https://dead.example.com/x"
        claim_line = f"- claim [VERIFIABLE] {url}"
        body = claim_line

        # Simulate the gate↔resolve loop with a URL that never validates-live.
        def _dead_validate(u, **kw):
            return {"url": u, "validated_live": False, "http_status": 404, "error_kind": ""}

        state = {
            "merged_report": body,
            "provenance_ledger": [],
            "validated_urls": {},
            "citation_repair_attempts": 0,
        }
        gate_visits = 0
        with (
            patch("aido.nodes.citation_enforcement.validate_url_live", _dead_validate),
            patch(
                "aido.research.web_fetch.fetch_and_extract_doc", side_effect=RuntimeError("dead")
            ),
        ):
            goto = None
            for _ in range(10):  # bounded so a real infinite loop fails the test
                gate_visits += 1
                cmd = citation_enforcement_gate(state)
                goto = cmd.goto
                state.update(cmd.update)
                if goto == "commit_report":
                    break
                if goto == "classify_and_tag":
                    break
                # goto == resolve_citations
                upd = resolve_citations_node(state)
                state.update(upd)
        assert goto == "classify_and_tag"  # exhausted to the terminal exit, not looping forever
        assert state["citation_repair_attempts"] == CITATION_REPAIR_MAX_ATTEMPTS
        assert gate_visits <= CITATION_REPAIR_MAX_ATTEMPTS + 1
