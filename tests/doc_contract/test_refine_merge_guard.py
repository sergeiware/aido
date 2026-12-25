"""D17 — refine merge primitive + regression guard + synthesis constraint.

Covers:
  (d) _check_refine_guard / write_region guard — fail-loud on silent shrink/drop
  (b)+(e) _merge_region / write_region(mode="merge") — supersede/append/preserve + footnote carry
  (c) round_synthesis._build_existing_inventory — preserve-or-supersede inventory threading
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aido.doc_contract import RefineGuardBlocked, parse_regions, write_region
from aido.doc_contract.region_writer import _check_refine_guard, _merge_region

RESEARCH_FRONTMATTER = """---
title: "Refine Doc"
category: research
status: complete
template_version: "research-1.0.0"
---

"""

# A "mature" body: 4 sections, 3 footnote definitions.
MATURE_BODY = """## Temporal Scope
Primary: 2026.

## Executive Summary
1. Finding one [^1].
2. Finding two [^2].

## Findings by Question
Detailed analysis with a citation [^3].

## Sources
[^1]: Source one. https://a.example
[^2]: Source two. https://b.example
[^3]: Source three. https://c.example
"""


def _make_doc(tmp_path: Path, body: str) -> Path:
    """Write a valid markered research doc whose `body` region holds `body`."""
    raw = (
        RESEARCH_FRONTMATTER
        + '<!-- doc:region name="body" kind="replaceable" -->\n'
        + body
        + '<!-- /doc:region name="body" -->\n'
    )
    p = tmp_path / "doc.md"
    p.write_text(raw, encoding="utf-8")
    return p


def _body_of(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    regions = parse_regions(raw)
    body = next(r for r in regions if r.name == "body")
    lines = raw.splitlines(keepends=True)
    return "".join(lines[body.content_start_line - 1 : body.close_line - 1])


# ---------------------------------------------------------------------------
# (d) Regression guard — _check_refine_guard (pure)
# ---------------------------------------------------------------------------


def test_guard_blocks_dropped_footnote_defs():
    new = MATURE_BODY.replace("[^2]: Source two. https://b.example\n", "").replace(
        "[^3]: Source three. https://c.example\n", ""
    )
    with pytest.raises(RefineGuardBlocked) as exc:
        _check_refine_guard(MATURE_BODY, new, "body", Path("doc.md"), max_shrink_pct=0.40)
    assert "footnote definition" in str(exc.value)
    assert "[^2]" in str(exc.value)


def test_guard_blocks_shrink_past_threshold():
    new = "## Executive Summary\nGutted. [^1]\n\n## Sources\n[^1]: x. https://a\n[^2]: y. https://b\n[^3]: z. https://c\n"
    # keeps all footnote defs + the Sources heading, but drops most sections/length
    with pytest.raises(RefineGuardBlocked) as exc:
        _check_refine_guard(MATURE_BODY, new, "body", Path("doc.md"), max_shrink_pct=0.40)
    assert "shrinks" in str(exc.value) or "section heading" in str(exc.value)


def test_guard_blocks_dropped_section_heading():
    # Drop the "Findings by Question" heading but keep length + all footnote defs.
    new = MATURE_BODY.replace(
        "## Findings by Question\nDetailed analysis with a citation [^3].",
        "Detailed analysis with a citation [^3]. " + ("padding " * 40),
    )
    with pytest.raises(RefineGuardBlocked) as exc:
        _check_refine_guard(MATURE_BODY, new, "body", Path("doc.md"), max_shrink_pct=0.40)
    assert "section heading" in str(exc.value)
    assert "Findings by Question" in str(exc.value)


def test_guard_allows_legitimate_growth():
    new = (
        MATURE_BODY.rstrip("\n")
        + "\n\n## New Findings\nMore detail [^4].\n[^4]: Source four. https://d.example\n"
    )
    # Should NOT raise — nothing dropped, body grew.
    _check_refine_guard(MATURE_BODY, new, "body", Path("doc.md"), max_shrink_pct=0.40)


def test_guard_exempts_placeholder_first_write():
    placeholder = "(synthesis will populate this region)\n"
    tiny_new = "## Temporal Scope\n2026.\n"
    # placeholder -> real first write is legitimate, never "loss".
    _check_refine_guard(placeholder, tiny_new, "body", Path("doc.md"), max_shrink_pct=0.40)


def test_guard_message_is_actionable():
    new = "## Executive Summary\ntiny\n"
    with pytest.raises(RefineGuardBlocked) as exc:
        _check_refine_guard(MATURE_BODY, new, "body", Path("doc.md"), max_shrink_pct=0.40)
    msg = str(exc.value)
    assert "allow_shrink" in msg and "merge" in msg


# ---------------------------------------------------------------------------
# (b)+(e) Merge primitive — _merge_region (pure)
# ---------------------------------------------------------------------------


def test_merge_preserves_omitted_section():
    # New body omits "Findings by Question" entirely.
    new = "## Executive Summary\n1. Updated finding [^1].\n\n## Sources\n[^1]: Source one. https://a.example\n"
    merged = _merge_region(MATURE_BODY, new)
    assert "## Findings by Question" in merged  # preserved
    assert "Detailed analysis with a citation [^3]." in merged  # its content preserved


def test_merge_supersedes_same_heading_in_place():
    new = "## Executive Summary\n1. COMPLETELY NEW summary [^1].\n"
    merged = _merge_region(MATURE_BODY, new)
    assert "COMPLETELY NEW summary" in merged  # superseded content present
    assert "Finding two [^2]" not in merged  # old exec-summary body replaced
    assert "## Temporal Scope" in merged  # other sections preserved
    assert "## Findings by Question" in merged


def test_merge_appends_new_heading():
    new = "## Brand New Section\nFresh content [^9].\n[^9]: New source. https://z.example\n"
    merged = _merge_region(MATURE_BODY, new)
    assert "## Brand New Section" in merged
    assert "## Temporal Scope" in merged  # existing preserved


def test_merge_carries_dropped_footnote_def_forward():
    # New supersedes Sources but drops [^3]'s definition.
    new = "## Sources\n[^1]: Source one. https://a.example\n[^2]: Source two. https://b.example\n"
    merged = _merge_region(MATURE_BODY, new)
    assert "[^3]: Source three. https://c.example" in merged  # carried forward (no orphan)


def test_merge_no_duplicate_footnote_defs():
    # Existing + new both define [^1]; merged must have exactly one [^1]: line.
    new = "## Executive Summary\n1. New [^1].\n\n## Sources\n[^1]: Source one UPDATED. https://a.example\n"
    merged = _merge_region(MATURE_BODY, new)
    assert merged.count("[^1]:") == 1


def test_merge_via_write_region_preserves_content(tmp_path):
    p = _make_doc(tmp_path, MATURE_BODY)
    # A refine that drops a whole section + footnote defs — merge must restore them.
    new = "## Executive Summary\n1. Refreshed [^1].\n\n## Sources\n[^1]: Source one. https://a.example\n"
    write_region(p, "body", new, mode="merge", doc_kind="research")
    body = _body_of(p)
    assert "## Findings by Question" in body  # preserved
    assert "[^2]: Source two" in body  # carried
    assert "[^3]: Source three" in body  # carried
    assert "Refreshed [^1]" in body  # superseded section applied


def test_merge_not_silent_overwrite(tmp_path):
    # Guard against regression: mode="merge" must NOT behave like a plain overwrite.
    p = _make_doc(tmp_path, MATURE_BODY)
    new = "## Executive Summary\nonly this [^1].\n[^1]: Source one. https://a.example\n"
    write_region(p, "body", new, mode="merge", doc_kind="research")
    body = _body_of(p)
    # If merge had silently overwritten, Temporal Scope would be gone.
    assert "## Temporal Scope" in body


# ---------------------------------------------------------------------------
# write_region guard wiring (integration)
# ---------------------------------------------------------------------------


def test_write_region_guard_blocks_refine_overwrite(tmp_path):
    p = _make_doc(tmp_path, MATURE_BODY)
    gutted = "## Executive Summary\ntiny\n"
    with pytest.raises(RefineGuardBlocked):
        write_region(p, "body", gutted, mode="refine", doc_kind="research")
    # Original content untouched on disk (write aborted before atomic_write).
    assert "## Findings by Question" in _body_of(p)


def test_write_region_allow_shrink_bypasses_guard(tmp_path):
    p = _make_doc(tmp_path, MATURE_BODY)
    gutted = "## Executive Summary\ntiny legitimate condensation\n"
    write_region(p, "body", gutted, mode="refine", doc_kind="research", allow_shrink=True)
    assert "tiny legitimate condensation" in _body_of(p)


def test_write_region_shrink_guard_disabled_bypasses(tmp_path):
    p = _make_doc(tmp_path, MATURE_BODY)
    gutted = "## Executive Summary\ntiny\n"
    write_region(p, "body", gutted, mode="refine", doc_kind="research", shrink_guard=False)
    assert "tiny" in _body_of(p)


def test_write_region_create_mode_no_guard(tmp_path):
    # mode=None (create/overwrite) is exempt — guard only fires on refine/update/merge.
    p = _make_doc(tmp_path, MATURE_BODY)
    smaller = "## Just This\nsmall [^1].\n[^1]: x. https://a.example\n"
    write_region(p, "body", smaller, mode=None, doc_kind="research")
    assert "## Just This" in _body_of(p)


# ---------------------------------------------------------------------------
# (c) Synthesis preserve-or-supersede inventory
# ---------------------------------------------------------------------------


def test_inventory_empty_when_not_refine():
    from aido.nodes.round_synthesis import _build_existing_inventory

    assert _build_existing_inventory({"refine_mode": False}) == ""


def test_inventory_empty_when_no_report_path():
    from aido.nodes.round_synthesis import _build_existing_inventory

    assert _build_existing_inventory({"refine_mode": True}) == ""


def test_inventory_lists_sections_and_footnotes(tmp_path):
    from aido.nodes.round_synthesis import _build_existing_inventory

    p = _make_doc(tmp_path, MATURE_BODY)
    block = _build_existing_inventory({"refine_mode": True, "report_path": str(p)})
    assert "preserve-or-supersede" in block.lower()
    assert "Temporal Scope" in block
    assert "Findings by Question" in block
    assert "[^1]" in block and "[^3]" in block
