"""TASK-0: synthesis emits TASK-0 footnotes + APA Sources, with a deterministic
inline-URL→footnote converter and the TASK-0 gate as a fail-loud format verifier.

Covers:
- T-01 the synthesis prompt contract (instructs [VERIFIABLE][^N] + APA [^N]: Sources);
- T-02 the deterministic converter (happy / multi-URL / dedup / non-VERIFIABLE-untouched
  / no-URL / idempotent / partial-no-op / numeric+integrity / map_refs boundary);
- T-03 citation_format_node wiring (converts no-footnote inline-URL body; parity no-ops;
  partial-doc straggler left for the gate; smoke no-op);
- T-04 the gate's format-conformance verifier (D3=(b): surfaces loudly, does not consume
  the correctness attempt cap; correctness parity preserved).

Every test asserts on concrete output/routing/state — each fails if the function body is
replaced with ``pass`` / a no-op.
"""

from __future__ import annotations

from aido.nodes.citation_enforcement import (
    CITATION_REPAIR_MAX_ATTEMPTS,
    ISSUE_OFF_STANDARD_FORMAT,
    check_format_conformance,
    citation_enforcement_gate,
)
from aido.nodes.citation_format import (
    check_doc_citation_integrity,
    citation_format_node,
    convert_inline_urls_to_footnotes,
)
from aido.nodes.round_synthesis import _SYNTHESIS_SYSTEM


def _supported(url: str, claim: str = "the measured latency was 200ms") -> list:
    return [{"source_url": url, "claim": claim, "verdict": "SUPPORTED"}]


# ---------------------------------------------------------------------------
# T-01 — synthesis prompt contract
# ---------------------------------------------------------------------------


class TestSynthesisPromptContract:
    def test_prompt_instructs_inline_footnote_after_tier_tag(self):
        assert "[VERIFIABLE][^N]" in _SYNTHESIS_SYSTEM

    def test_prompt_instructs_apa_footnote_definitions_under_sources(self):
        # A [^N]: definition form and the APA "(Year)." shape are both instructed.
        assert "[^N]:" in _SYNTHESIS_SYSTEM
        assert "## Sources" in _SYNTHESIS_SYSTEM

    def test_prompt_restricts_footnotes_to_verifiable_tier(self):
        # TASK-0: only [VERIFIABLE] carries footnotes; others do not.
        assert "ONLY `[VERIFIABLE]` claims carry footnotes" in _SYNTHESIS_SYSTEM

    def test_prompt_preserves_aido132_url_backed_contract(self):
        # Parity: the TASK-0 "[VERIFIABLE] is a CONTRACT backed by a live URL" rule stays.
        assert "is a CONTRACT" in _SYNTHESIS_SYSTEM
        assert "Fetched + Verified Provenance" in _SYNTHESIS_SYSTEM


# ---------------------------------------------------------------------------
# T-02 — deterministic converter
# ---------------------------------------------------------------------------


class TestInlineUrlToFootnote:
    def test_basic_inline_url_becomes_footnote(self):
        body = "## Findings\nThe sky is blue [VERIFIABLE] — https://example.com/a\n"
        out = convert_inline_urls_to_footnotes(body)
        assert "[VERIFIABLE][^1]" in out
        assert "https://example.com/a" not in out.split("## Sources")[0]  # not inline anymore
        assert "[^1]:" in out
        assert "https://example.com/a" in out  # now in the Sources def

    def test_dedup_same_url_shares_one_footnote_number(self):
        body = (
            "Claim one [VERIFIABLE] — https://example.com/a\n"
            "Claim two [VERIFIABLE] — https://example.com/a\n"
        )
        out = convert_inline_urls_to_footnotes(body)
        assert out.count("[^1]:") == 1  # one definition
        assert out.count("[VERIFIABLE][^1]") == 2  # both claims share [^1]
        assert "[^2]" not in out

    def test_multi_url_claim_gets_ascending_refs(self):
        body = "Claim [VERIFIABLE] — https://example.com/a https://example.com/b\n"
        out = convert_inline_urls_to_footnotes(body)
        assert "[VERIFIABLE][^1][^2]" in out
        assert "[^1]:" in out and "[^2]:" in out

    def test_non_verifiable_tier_with_url_is_untouched(self):
        # TASK-0: [HEURISTIC]/[INFERENCE] carry NO footnote (F-1).
        body = "A guess [HEURISTIC] — https://example.com/a\n"
        out = convert_inline_urls_to_footnotes(body)
        assert out == body  # unchanged — no [^N] inserted, no Sources added
        assert "[^" not in out

    def test_claim_with_no_url_is_left_untagged(self):
        body = "An unsourced claim [VERIFIABLE]\n"
        out = convert_inline_urls_to_footnotes(body)
        assert out == body  # nothing convertible → unchanged
        assert "[^" not in out

    def test_idempotent_on_already_footnoted_doc(self):
        body = "Claim [VERIFIABLE][^1]\n\n## Sources\n\n[^1]: [t](https://example.com/a).\n"
        assert convert_inline_urls_to_footnotes(body) == body  # [^ present → no-op

    def test_partial_footnote_doc_is_noop(self):
        # One footnoted claim + one inline straggler: [^ present → converter no-ops; the
        # straggler is the gate's job (OQ2 / F-3).
        body = (
            "Claim one [VERIFIABLE][^1]\n"
            "Claim two [VERIFIABLE] — https://example.com/b\n\n"
            "## Sources\n\n[^1]: [t](https://example.com/a).\n"
        )
        assert convert_inline_urls_to_footnotes(body) == body

    def test_output_has_numeric_labels_and_passes_integrity(self):
        body = "Claim [VERIFIABLE] — https://example.com/a\n"
        out = convert_inline_urls_to_footnotes(body)
        # renumber-free converter output is already integrity-clean with numeric labels.
        assert "[^1]:" in out
        assert check_doc_citation_integrity(out) == []

    def test_markdown_link_and_backfill_form_convert(self):
        body = "Claim [VERIFIABLE] ([source](https://example.com/a))\n"
        out = convert_inline_urls_to_footnotes(body)
        assert "[VERIFIABLE][^1]" in out
        assert "([source]" not in out  # the backfill decoration was consumed
        assert "https://example.com/a" in out

    def test_url_only_in_sources_is_not_converted(self):
        # TS-2 / map_refs boundary: a [VERIFIABLE] claim whose URL lives only in a
        # separate ## Sources entry (not inline on the claim) is NOT auto-converted —
        # the semantic mapping is out of scope; the gate flags it as off-standard.
        body = (
            "The latency was 200ms [VERIFIABLE]\n\n## Sources\n\n- [bench](https://example.com/a)\n"
        )
        out = convert_inline_urls_to_footnotes(body)
        assert out == body  # claim has no inline URL → left unconverted (no [^N] inserted)

    def test_empty_body_is_noop(self):
        assert convert_inline_urls_to_footnotes("") == ""


class TestReformatDocParity:
    def test_reformat_doc_unaffected_by_converter_change(self):
        # TS-3: T-02 shares citation_format.py with reformat_doc / `aido citations
        # reformat`; assert that path still converts a bullet ## Sources to footnote defs
        # (the converter must not shadow _convert_bullet_sources_to_defs).
        from aido.nodes.citation_format import reformat_doc

        doc = "Finding one.[^1]\n\n## Sources\n\n- [Title](https://example.com/a) — a note\n"
        out, issues = reformat_doc(doc)
        assert "[^1]: [Title](https://example.com/a)." in out  # APA def emitted as before


# ---------------------------------------------------------------------------
# T-03 — citation_format_node wiring
# ---------------------------------------------------------------------------


class TestNodeConverts:
    def test_no_footnote_inline_url_body_is_converted(self):
        body = "Claim [VERIFIABLE] — https://example.com/a\n"
        out = citation_format_node({"merged_report": body})
        assert out  # not a no-op
        assert "[VERIFIABLE][^1]" in out["merged_report"]
        assert "[^1]:" in out["merged_report"]
        assert out["claude_findings"] == out["merged_report"]

    def test_no_footnotes_and_no_inline_urls_is_noop(self):
        out = citation_format_node({"merged_report": "Just prose [INFERENCE], no urls.\n"})
        assert out == {}

    def test_partial_footnote_straggler_left_for_gate(self):
        # [^ present → converter skips; renumber runs but the inline straggler is NOT
        # footnoted (it remains inline) — the gate is the backstop, not the node.
        body = (
            "Claim one [VERIFIABLE][^1]\n"
            "Claim two [VERIFIABLE] — https://example.com/b\n\n"
            "## Sources\n\n[^1]: [t](https://example.com/a).\n"
        )
        out = citation_format_node({"merged_report": body})
        result = out.get("merged_report", body)
        assert "https://example.com/b" in result  # straggler still inline
        assert "[VERIFIABLE][^2]" not in result  # not auto-footnoted

    def test_smoke_mode_is_noop(self):
        out = citation_format_node(
            {"smoke_mode": True, "merged_report": "Claim [VERIFIABLE] — https://example.com/a"}
        )
        assert out == {}

    def test_empty_body_is_noop(self):
        assert citation_format_node({"merged_report": ""}) == {}


# ---------------------------------------------------------------------------
# T-04 — gate format-conformance verifier (D3=(b))
# ---------------------------------------------------------------------------


class TestGateFormatConformance:
    def test_inline_url_only_verifiable_is_flagged_loudly_not_silently(self):
        # Correctness-clean (url in ledger + validated) but off-standard format.
        url = "https://example.com/a"
        state = {
            "merged_report": f"Claim [VERIFIABLE] {url}",
            "provenance_ledger": _supported(url),
            "validated_urls": {url: {"validated_live": True}},
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "commit_report"  # doc not lost
        assert cmd.update["citation_enforcement_complete"] is True
        fmt = cmd.update.get("citation_format_violations")
        assert fmt and fmt[0]["issue_type"] == ISSUE_OFF_STANDARD_FORMAT

    def test_on_standard_footnoted_doc_has_no_format_violation(self):
        url = "https://example.com/a"
        body = f"Claim [VERIFIABLE][^1]\n\n## Sources\n\n[^1]: [t]({url}).\n"
        state = {
            "merged_report": body,
            "provenance_ledger": _supported(url),
            "validated_urls": {url: {"validated_live": True}},
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "commit_report"
        assert cmd.update["citation_enforcement_complete"] is True
        assert "citation_format_violations" not in cmd.update

    def test_correctness_violation_does_not_consume_cap_for_format(self):
        # A missing-url correctness violation still routes to resolve (parity); the format
        # verifier path is not taken while correctness is dirty.
        state = {
            "merged_report": "Claim [VERIFIABLE]",  # missing url → correctness violation
            "provenance_ledger": [],
            "citation_repair_attempts": 0,
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "resolve_citations"
        assert len(cmd.update["citation_violations"]) == 1
        assert "citation_format_violations" not in cmd.update

    def test_correctness_parity_exhausted_routes_to_classify(self):
        state = {
            "merged_report": "Claim [VERIFIABLE]",
            "provenance_ledger": [],
            "citation_repair_attempts": CITATION_REPAIR_MAX_ATTEMPTS,
        }
        cmd = citation_enforcement_gate(state)
        assert cmd.goto == "classify_and_tag"


class TestCheckFormatConformance:
    def test_inline_url_verifiable_is_off_standard(self):
        out = check_format_conformance("Claim [VERIFIABLE] — https://example.com/a")
        assert len(out) == 1
        assert out[0]["issue_type"] == ISSUE_OFF_STANDARD_FORMAT

    def test_footnoted_verifiable_is_conformant(self):
        body = "Claim [VERIFIABLE][^1]\n\n## Sources\n\n[^1]: [t](https://example.com/a).\n"
        assert check_format_conformance(body) == []

    def test_non_verifiable_inline_url_is_not_a_format_violation(self):
        # Only [VERIFIABLE] claims must be footnoted; an inline URL on prose is ignored.
        assert check_format_conformance("See [INFERENCE] https://example.com/a") == []

    def test_orphan_footnote_def_is_flagged(self):
        body = (
            "Claim [VERIFIABLE][^1]\n\n## Sources\n\n[^1]: [t](https://x).\n[^2]: [u](https://y).\n"
        )
        out = check_format_conformance(body)
        assert any("[^2]" in v["detail"] for v in out)

    def test_empty_body_is_conformant(self):
        assert check_format_conformance("") == []
