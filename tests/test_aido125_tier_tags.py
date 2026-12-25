"""TASK-0 T-03: tier-tag short-form rename via the single-source-of-truth constant.

Covers AD-1(c): the four confidence tiers are defined once in
``aido.research.tier_tags`` and every consumer (the TASK-0 gate, the synthesis +
appendix render, the verify tag-regex) keys on the *flipped* short token — so the
gate cannot go blind after the rename.
"""

from __future__ import annotations

import pathlib

import pytest

from aido.nodes.citation_enforcement import ISSUE_MISSING_URL, check_citations
from aido.research import tier_tags
from aido.research.provenance import VERDICT_SUPPORTED, render_provenance_appendix

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "aido"


class TestTierTagConstants:
    def test_short_forms(self):
        assert tier_tags.VERIFIABLE == "[VERIFIABLE]"
        assert tier_tags.HEURISTIC == "[HEURISTIC]"
        assert tier_tags.INFERENCE == "[INFERENCE]"
        assert tier_tags.NO_SOURCE == "[NO SOURCE]"

    def test_tier_tags_tuple_and_alternation(self):
        assert tier_tags.TIER_TAGS == ("[VERIFIABLE]", "[HEURISTIC]", "[INFERENCE]", "[NO SOURCE]")
        assert tier_tags.tier_tag_alternation() == "VERIFIABLE|HEURISTIC|INFERENCE|NO SOURCE"

    def test_is_tier_tag(self):
        assert tier_tags.is_tier_tag("a claim [VERIFIABLE][^1]")
        assert not tier_tags.is_tier_tag("a claim with no tag")


class TestSingleSourceOfTruth:
    """AD-1(c): the long literal is gone everywhere except tier_tags.py; consumers import."""

    def test_long_literal_only_in_tier_tags(self):
        offenders = []
        for path in _SRC.rglob("*.py"):
            if path.name == "tier_tags.py":
                continue
            if "[VERIFIABLE FACT]" in path.read_text(encoding="utf-8"):
                offenders.append(str(path.relative_to(_SRC)))
        assert offenders == [], f"long tier literal still hard-coded in: {offenders}"

    def test_consumers_import_the_constant(self):
        enforcement = (_SRC / "nodes" / "citation_enforcement.py").read_text(encoding="utf-8")
        assert "from aido.research.tier_tags import VERIFIABLE" in enforcement
        assert "_VERIFIABLE_FACT" not in enforcement  # local literal removed


class TestGateMatchesFlippedToken:
    """Parity: the TASK-0 gate flags a URL-less claim using the NEW token (not blind)."""

    def test_urlless_verifiable_short_token_is_flagged(self):
        body = "Grouping works by a shared thread id [VERIFIABLE][^1]."
        violations = check_citations(body, ledger=[], validated_urls={})
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_MISSING_URL

    def test_old_long_token_is_not_matched(self):
        # A doc still using the OLD long tag is NOT treated as a verifiable claim by the
        # flipped gate (clean rename, no dual-support) — confirms the flip is complete.
        body = "Legacy claim [VERIFIABLE FACT] with no url."
        assert check_citations(body, ledger=[], validated_urls={}) == []


class TestRenderUsesFlippedToken:
    def test_appendix_renders_short_verifiable(self):
        ledger = [
            {
                "verdict": VERDICT_SUPPORTED,
                "claim": "X emits OTel",
                "source_url": "https://a",
                "verbatim_quote": "X emits OpenTelemetry",
            }
        ]
        out = render_provenance_appendix(ledger, "doc.provenance.jsonl")
        assert "[VERIFIABLE]" in out
        assert "[VERIFIABLE FACT]" not in out


class TestVerifyRegexMatchesShortTags:
    def test_regex_built_from_alternation(self):
        from aido.nodes.verify_and_remediate import _TAG_RE

        assert _TAG_RE.findall("a [VERIFIABLE] b [HEURISTIC] c [INFERENCE] d [NO SOURCE]") == [
            "VERIFIABLE",
            "HEURISTIC",
            "INFERENCE",
            "NO SOURCE",
        ]
        assert _TAG_RE.findall("legacy [VERIFIABLE FACT]") == []


class TestFailurePathOrphanRef:
    def test_verifiable_ref_with_no_def_is_a_missing_url_violation(self):
        # [^9] has no matching `[^9]:` definition and no inline URL -> the gate flags it.
        body = "Claim with a dangling footnote [VERIFIABLE][^9]."
        violations = check_citations(body, ledger=[], validated_urls={})
        assert len(violations) == 1
        assert violations[0]["issue_type"] == ISSUE_MISSING_URL


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
