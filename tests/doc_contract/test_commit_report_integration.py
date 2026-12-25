"""End-to-end test for commit_report_node ↔ markered research stub (T-1.6).

Exercises the full Phase 1 flow:
  1. Start with a marked research stub (template_version: research-1.0.0).
  2. Run commit_report_node with a synthesis + verify_and_remediate state.
  3. Assert the body region is overwritten, frontmatter updated, run_history
     gains a provenance block embedding verify_and_remediate findings +
     ambiguous items (per F-MS-7), and ambiguous_items region populated.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_MARKERED_STUB = """\
---
title: "Integration test"
category: research
status: stub
source: stub
template_version: "research-1.0.0"
---

# Integration test

<!-- doc:region name="context" kind="immutable" -->

## Context

Original framing — frozen.

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

PROMPT — FROZEN.

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""

_SYNTHESIS = "## Temporal Scope\n\nPrimary: 2026.\n\n## Findings\n\n- one\n- two\n"

_FIX_LOG = [
    {
        "n": 1,
        "class": "stale_xref",
        "location": "§Q1",
        "action": 'Updated "see D14" → "see D9"',
        "reason": "D14 was renumbered",
    }
]

_AMBIGUOUS = [
    {
        "n": 1,
        "class": "tag_downgrade",
        "location": "§Q2",
        "default_action": "kept_new",
        "concern": "Evidence is a blog index, not specific claim",
        "recommended_action": "Confirm intended tag",
    }
]


def _make_state(report: Path) -> dict:
    return {
        "report_path": str(report),
        "merged_report": _SYNTHESIS,
        "claude_findings": _SYNTHESIS,
        "research_prompt": "integration test",
        "registry_id": "R-99",
        "verify_fix_log": _FIX_LOG,
        "verify_ambiguous_items": _AMBIGUOUS,
        "verify_summary": "1 fix; 1 ambiguous",
        "verify_model": "opus",
        "round_number": 2,
        "current_loop": 1,
        "max_loops": 2,
        "run_stats": {},
        "messages": [],
        "research_config": {"mode": "solo"},
    }


def test_commit_report_markered_stub_end_to_end(tmp_path, monkeypatch):
    from aido.nodes.research import commit_report_node

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
    )

    report = tmp_path / "doc.md"
    report.write_text(_MARKERED_STUB, encoding="utf-8")

    commit_report_node(_make_state(report))

    final = report.read_text(encoding="utf-8")

    # Frontmatter updates
    assert "status: complete" in final
    assert "source: opus-" in final
    assert "registry_id: R-99" in final
    assert "template_version" in final  # preserved

    # Immutable regions untouched
    assert "Original framing — frozen." in final
    assert "PROMPT — FROZEN." in final

    # Body region overwritten
    assert "## Temporal Scope" in final
    assert "Primary: 2026." in final
    assert "(synthesis will populate)" not in final

    # Run history gained a provenance block AND embedded verify_and_remediate
    # per F-MS-7
    assert "### Run " in final
    assert "verify_and_remediate" in final
    assert "fix_count=1" in final
    assert "ambiguous_count=1" in final
    assert "[stale_xref] §Q1" in final
    assert "[AMBIGUOUS tag_downgrade]" in final

    # Ambiguous items region populated (placeholder removed, block appended)
    assert "(none yet" not in final or final.count("(none yet") == 0
    assert "**Concern:** Evidence is a blog index" in final
    assert "**Recommended action:** Confirm intended tag" in final

    # Region structure remains intact post-write
    from aido.doc_contract import parse_regions

    regions = parse_regions(final)
    names = [r.name for r in regions]
    assert names == [
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "run_history",
    ]


def test_commit_report_marker_less_stub_blocks_with_helpful_message(tmp_path, monkeypatch):
    """Sanity check that the hard-block behaviour reaches commit_report's callsite."""
    from aido.doc_contract import RegionMarkersAbsent
    from aido.nodes.research import commit_report_node

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: type("R", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
    )

    report = tmp_path / "doc.md"
    report.write_text("# Plain doc\n\n## Appendix: Research Prompt\n\nfooter.\n", encoding="utf-8")

    with pytest.raises(RegionMarkersAbsent) as exc:
        commit_report_node(_make_state(report))

    msg = str(exc.value)
    assert "aido migrate-doc" in msg
    assert "aido migrate-docs" in msg
    assert "aido migrate-all-projects" in msg
