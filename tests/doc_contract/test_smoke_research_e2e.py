"""T-1.8 — TASK-0 end-to-end smoke test for the research graph.

The research smoke test catches the integration-level regressions that no per-node
test surfaces (state plumbing between nodes, registry resolution at write time,
run_history region append behaviour, frontmatter mutation order).

The three named tests required by the design doc Phase 1 T-1.8 spec:
  1. test_smoke_research_end_to_end_with_markered_stub
  2. test_smoke_research_marker_less_stub_blocks
  3. test_smoke_research_refine_no_duplicate_h2  (the TASK-0 trigger-bug
     regression — running commit_report twice must NOT duplicate H2 sections)

CLI smoke (manual verification, document for reproducibility):
  $ aido stub create --kind research --title "Smoke" /tmp/aido-smoke-stub.md
  $ aido research --smoke "smoke test query" --report /tmp/aido-smoke-stub.md
  Then verify on-disk doc has the 7 ACs (body replaced, status:complete,
  source:opus-<date>, single Run block, context preserved, appendix preserved,
  region structure intact).
"""

from __future__ import annotations

import datetime
import subprocess
from pathlib import Path

import pytest

from aido.doc_contract import RegionMarkersAbsent, parse_regions

_MARKERED_STUB = """\
---
title: "TASK-0 smoke test"
category: research
status: stub
source: stub
template_version: "research-1.0.0"
---

# TASK-0 smoke test

<!-- doc:region name="context" kind="immutable" -->

## Context

CONTEXT_FROZEN_CANARY — must not change across runs.

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

APPENDIX_FROZEN_CANARY — must not change across runs.

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""

_FIRST_SYNTHESIS = """\
## Temporal Scope

Primary: 2026. Pre-2024 as background only.

## Executive Summary

1. Finding one.
2. Finding two.

## Findings by Question

### Q1

Body content for Q1.

## Sources

- [Source A](https://example.com/a) — primary citation.
"""

_REFINED_SYNTHESIS = """\
## Temporal Scope

Primary: 2026. Pre-2024 as background only.

## Executive Summary

1. Finding one (refined).
2. Finding two (refined).
3. Finding three (new in refine).

## Findings by Question

### Q1

Body content for Q1 (refined).

## Sources

- [Source A](https://example.com/a) — primary citation.
- [Source B](https://example.com/b) — new source.
"""


def _state_for_commit(report: Path, synthesis: str, *, refine: bool = False) -> dict:
    return {
        "report_path": str(report),
        "merged_report": synthesis,
        "claude_findings": synthesis,
        "research_prompt": "smoke test query",
        "registry_id": "R-SMOKE",
        "refine_mode": refine,
        "round_number": 2 if refine else 1,
        "current_loop": 1,
        "max_loops": 2,
        "run_stats": {},
        "messages": [],
        "research_config": {"mode": "solo"},
    }


def _run_commit(state: dict, monkeypatch, tmp_path) -> None:
    from aido.nodes.research import commit_report_node

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
    )
    commit_report_node(state)


# ---------------------------------------------------------------------------
# Test 1 — end-to-end on a markered stub (the 7 ACs)
# ---------------------------------------------------------------------------


def test_smoke_research_end_to_end_with_markered_stub(tmp_path, monkeypatch):
    """7 ACs per design § T-1.8 deliverable 1(a)-(g)."""
    report = tmp_path / "smoke.md"
    report.write_text(_MARKERED_STUB, encoding="utf-8")

    _run_commit(_state_for_commit(report, _FIRST_SYNTHESIS), monkeypatch, tmp_path)
    final = report.read_text(encoding="utf-8")

    # (a) body region content replaced with synthesis
    assert "## Temporal Scope" in final
    assert "Primary: 2026." in final
    assert "(synthesis will populate)" not in final

    # (b) frontmatter status + source
    assert "status: complete" in final
    # Must match how research.py derives it: `datetime.now(UTC).date()`. Using
    # `date.today()` (local) made this assertion fail whenever the machine's local
    # date differed from the UTC date — a real flake window every night (DTZ011).
    today = datetime.datetime.now(datetime.UTC).date().isoformat()
    assert f"source: opus-{today}" in final
    assert "registry_id: R-SMOKE" in final

    # (c) run_history appended with exactly one Run block (no duplicates)
    run_history_count = final.count("### Run ")
    assert run_history_count == 1, f"expected 1 Run block, got {run_history_count}\n{final}"
    # No duplicate `## Run History` heading either — the region is the heading
    assert final.count("## Run History") == 1

    # (d) context region content unchanged
    assert "CONTEXT_FROZEN_CANARY — must not change across runs." in final

    # (e) appendix_research_prompt content unchanged
    assert "APPENDIX_FROZEN_CANARY — must not change across runs." in final

    # (f) region structure intact — 5 regions in canonical order
    regions = parse_regions(final)
    assert [r.name for r in regions] == [
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "run_history",
    ]

    # (g) template_version preserved
    assert 'template_version: "research-1.0.0"' in final


# ---------------------------------------------------------------------------
# Test 2 — marker-less stub raises RegionMarkersAbsent with escalating message
# ---------------------------------------------------------------------------


def test_smoke_research_marker_less_stub_blocks(tmp_path, monkeypatch):
    """Hard-block sanity check: marker-less doc raises at commit_report callsite."""
    report = tmp_path / "unmarked.md"
    report.write_text(
        "# Plain doc\n\n## Findings\nold body\n\n## Appendix: Research Prompt\n\nfooter.\n",
        encoding="utf-8",
    )

    with pytest.raises(RegionMarkersAbsent) as exc:
        _run_commit(_state_for_commit(report, _FIRST_SYNTHESIS), monkeypatch, tmp_path)

    msg = str(exc.value)
    # All three migration tiers must be in the escalating fix message
    assert "aido migrate-doc" in msg
    assert "aido migrate-docs" in msg
    assert "aido migrate-all-projects" in msg
    assert "hard blocker" in msg.lower()


# ---------------------------------------------------------------------------
# Test 3 — REFINE NO-DUPLICATE-H2 (the TASK-0 trigger-bug regression)
# ---------------------------------------------------------------------------


def test_smoke_research_refine_no_duplicate_h2(tmp_path, monkeypatch):
    """Run commit_report TWICE on the same markered stub.

    Pre-TASK-0: Strategy 3 (`## Appendix:` insert-before, preserve prior body)
    silently produced docs with duplicate `## Temporal Scope`, duplicate
    `## Executive Summary`, etc. The user-facing symptom: refine v4 of the
    ai-ready-repos research doc had every H2 section twice.

    Post-TASK-0: write_region("body", ...) replaces the body region content
    wholesale, so the refined synthesis fully overwrites the initial synthesis.
    Run History gains a second `### Run N` block (APPEND_ONLY); immutable
    regions stay untouched.
    """
    report = tmp_path / "refine.md"
    report.write_text(_MARKERED_STUB, encoding="utf-8")

    # First run — initial synthesis
    _run_commit(_state_for_commit(report, _FIRST_SYNTHESIS), monkeypatch, tmp_path)
    after_first = report.read_text(encoding="utf-8")
    assert after_first.count("## Temporal Scope") == 1
    assert after_first.count("## Executive Summary") == 1
    assert after_first.count("### Run ") == 1

    # Second run — refine (different synthesis content)
    _run_commit(_state_for_commit(report, _REFINED_SYNTHESIS, refine=True), monkeypatch, tmp_path)
    after_refine = report.read_text(encoding="utf-8")

    # THE BUG IS DEAD: no duplicate H2 sections
    assert after_refine.count("## Temporal Scope") == 1, (
        f"DUPLICATE-H2 REGRESSION (TASK-0 trigger bug):\n{after_refine}"
    )
    assert after_refine.count("## Executive Summary") == 1
    assert after_refine.count("## Sources") == 1

    # Refined content replaced initial
    assert "Finding three (new in refine)" in after_refine
    assert "Body content for Q1 (refined)." in after_refine

    # Run History gained a second block (APPEND_ONLY preserved first block)
    assert after_refine.count("### Run ") == 2

    # Region structure still intact
    regions = parse_regions(after_refine)
    assert [r.name for r in regions] == [
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "run_history",
    ]

    # Immutable canaries still pristine
    assert "CONTEXT_FROZEN_CANARY — must not change across runs." in after_refine
    assert "APPENDIX_FROZEN_CANARY — must not change across runs." in after_refine


def test_smoke_research_refine_append_only_succeeds_under_cp1252_default_encoding(
    tmp_path, monkeypatch
):
    import builtins

    report = tmp_path / "refine_cp1252.md"
    report.write_text(_MARKERED_STUB, encoding="utf-8")

    real_open = builtins.open

    def _cp1252_default_open(file, mode="r", *args, **kwargs):
        if "b" not in mode and "encoding" not in kwargs:
            kwargs["encoding"] = "cp1252"
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _cp1252_default_open)

    _run_commit(_state_for_commit(report, _FIRST_SYNTHESIS), monkeypatch, tmp_path)
    _run_commit(_state_for_commit(report, _REFINED_SYNTHESIS, refine=True), monkeypatch, tmp_path)

    after_refine = report.read_text(encoding="utf-8")
    assert after_refine.count("### Run ") == 2
    assert "### Run 1 —" in after_refine
    assert "### Run 2 —" in after_refine
