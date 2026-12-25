"""TASK-0: refine merge structure, footnote contiguity, stray H1, run ordinal, and verify guard."""

from __future__ import annotations

import re

from aido.doc_contract import merge_region_bodies
from aido.nodes.research import _clean_query_summary, _next_run_number
from aido.nodes.verify_and_remediate import check_body_structure, remediate_body_structure


class TestMergeRegionStructure:
    def test_re_treated_q_sections_replace_in_place_without_duplicates_after_sources(self) -> None:
        existing = (
            "## Findings by Question\n\n"
            "### Q1: Evaluation Frameworks\n"
            "Original Q1 analysis [VERIFIABLE][^1].\n\n"
            "### Q2: Benchmark Coverage\n"
            "Original Q2 analysis [VERIFIABLE][^2].\n\n"
            "## Sources\n\n"
            "[^1]: Framework paper. https://example.com/q1\n"
            "[^2]: Benchmark paper. https://example.com/q2\n"
        )
        new = (
            "# Analysis Through the Steering Lens\n\n"
            "### Q1 — Evaluation Frameworks (Refined)\n"
            "Upgraded Q1 analysis [VERIFIABLE][^1].\n\n"
            "### Q3: Pricing Sources\n"
            "Brand new Q3 analysis [VERIFIABLE][^2].\n\n"
            "## Sources\n\n"
            "[^1]: New framework paper. https://example.com/q1-new\n"
            "[^2]: Pricing source. https://example.com/pricing\n"
        )

        merged = merge_region_bodies(existing, new)

        q1_headings = re.findall(r"^###\s+Q1\b.*$", merged, re.MULTILINE)
        assert len(q1_headings) == 1
        assert "Upgraded Q1 analysis" in merged
        assert "Original Q1 analysis" not in merged
        assert "Original Q2 analysis" in merged
        assert "### Q3: Pricing Sources" in merged
        assert not re.search(r"^#\s+", merged, re.MULTILINE)
        sources_pos = merged.index("## Sources")
        assert merged.index("### Q1") < sources_pos
        assert merged.index("### Q2") < sources_pos
        assert merged.index("### Q3: Pricing Sources") < sources_pos

    def test_footnotes_consolidate_into_single_contiguous_block_under_sources(self) -> None:
        existing = (
            "## Findings\n\n"
            "### Q1: Alpha\n"
            "Prior alpha [VERIFIABLE][^1].\n\n"
            "### Q2: Beta\n"
            "Prior beta [VERIFIABLE][^2].\n\n"
            "## Sources\n\n"
            "[^1]: Alpha src. https://example.com/alpha\n"
            "[^2]: Beta src. https://example.com/beta\n"
        )
        new = (
            "### Q1: Alpha\n"
            "Refined alpha [VERIFIABLE][^1].\n\n"
            "### Q3: Gamma\n"
            "New gamma [VERIFIABLE][^2].\n\n"
            "## Sources\n\n"
            "[^1]: Refined alpha src. https://example.com/alpha-v2\n"
            "[^2]: Gamma src. https://example.com/gamma\n"
        )

        merged = merge_region_bodies(existing, new)

        assert check_body_structure(merged) == []
        sources_tail = merged.split("## Sources", 1)[1]
        for label in ("[^1]:", "[^2]:", "[^3]:", "[^4]:"):
            assert label in sources_tail
            assert merged.count(label) == 1
        assert merged.split("## Sources", 1)[0].find("[^1]:") == -1


class TestRunHistoryOrdinalAndQueryClean:
    def test_next_run_number_increments_from_prior_max(self) -> None:
        existing = "## Run History\n\n### Run 1 — 2026-06-05T10:00:00+00:00\n- **Mode**: solo\n"
        assert _next_run_number(existing, fallback_loop=1) == 2

    def test_next_run_number_handles_multiple_prior_runs(self) -> None:
        existing = "### Run 1 — 2026-06-05T10:00:00+00:00\n### Run 3 — 2026-06-08T10:00:00+00:00\n"
        assert _next_run_number(existing, fallback_loop=1) == 4

    def test_next_run_number_falls_back_when_empty(self) -> None:
        assert _next_run_number("", fallback_loop=1) == 1

    def test_clean_query_summary_strips_leading_h1_and_newlines(self) -> None:
        raw = "# Analysis Through the Steering Lens\nFocus on pricing and evals."
        cleaned = _clean_query_summary(raw)
        assert not cleaned.startswith("#")
        assert "\n" not in cleaned
        assert "Analysis Through the Steering Lens" in cleaned


class TestVerifyBodyStructureGuard:
    def test_detects_duplicate_headings_stray_h1_and_fragmented_footnotes(self) -> None:
        corrupted = (
            "# Stray Synthesis Heading\n\n"
            "## Findings\n\n"
            "### Q1: Eval\n"
            "First copy [^1].\n\n"
            "## Sources\n\n"
            "[^2]: Second source. https://example.com/2\n\n"
            "### Q1 — Eval\n"
            "Duplicate copy [^2].\n\n"
            "[^1]: First source. https://example.com/1\n"
        )

        findings = check_body_structure(corrupted)
        classes = {f["class"] for f in findings}
        assert "stray_h1" in classes
        assert "duplicate_heading" in classes
        assert "fragmented_footnotes" in classes

    def test_ignores_headings_and_footnotes_inside_fenced_code_blocks(self) -> None:
        clean = (
            "## Findings\n\n"
            "```markdown\n"
            "# Example H1\n"
            "[^1]: Example def\n"
            "```\n\n"
            "Real finding [^1].\n\n"
            "## Sources\n\n"
            "[^1]: Real source. https://example.com/real\n"
        )
        assert check_body_structure(clean) == []

    def test_remediate_body_structure_strips_stray_h1_and_consolidates_footnotes(self) -> None:
        malformed = (
            "# Stray H1\n\n"
            "## Findings\n\n"
            "Claim one [^1] and two [^2].\n\n"
            "## Sources\n\n"
            "[^2]: Source two. https://example.com/2\n\n"
            "## Extra Section\n\n"
            "Extra prose.\n\n"
            "[^1]: Source one. https://example.com/1\n"
        )
        fixed, fixes = remediate_body_structure(malformed)
        assert fixes
        assert not re.search(r"^#\s+", fixed, re.MULTILINE)
        remaining_classes = {f["class"] for f in check_body_structure(fixed)}
        assert "stray_h1" not in remaining_classes
        assert "fragmented_footnotes" not in remaining_classes
        assert "[^1]: Source one. https://example.com/1" in fixed
        assert "[^2]: Source two. https://example.com/2" in fixed
