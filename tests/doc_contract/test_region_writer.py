"""Tests for aido.doc_contract.region_writer (parser + write_region + frontmatter).

Covers per T-1.7 spec:
1. Parser strict syntax + nesting + canary (quoted marker text inside content)
2. write_region markers path — REPLACEABLE / APPEND_ONLY / IMMUTABLE enforcement
3. write_region legacy fallback Strategies 1-4
4. ModeDependentKind dispatch in write_region (synthetic registry)
5. Atomic-write — interrupted .tmp leaves original intact
6. update_frontmatter_field — idempotency, insert_after, anchor-missing fallback
7. has_markers / region_names / immutable_regions / mutable_regions / is_stub
8. switch_region_kind — REPLACEABLE → IMMUTABLE transition
9. template_version unknown raises
10. Hard cutover raises RegionMarkersAbsent
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from aido.doc_contract import (
    DocKindUnknown,
    KindViolation,
    MalformedMarker,
    MismatchedRegionName,
    MissingClosingMarker,
    ModeDependentKind,
    NestedRegionError,
    RegionKind,
    RegionMarkersAbsent,
    RegionNotFound,
    RegionRegistry,
    UnknownTemplateVersion,
    has_markers,
    immutable_regions,
    is_stub,
    mutable_regions,
    parse_regions,
    region_names,
    switch_region_kind,
    update_frontmatter_field,
    write_region,
)
from aido.doc_contract import region_registry as _registry_module
from aido.doc_contract import region_writer as _writer_module

RESEARCH_FRONTMATTER = """---
title: "Smoke Doc"
category: research
status: complete
template_version: "research-1.0.0"
---

"""


# ---------------------------------------------------------------------------
# Parser tests
# ---------------------------------------------------------------------------


def test_parser_rejects_retired_aido_prefix():
    legacy_marker = "aido:" + "region"

    with pytest.raises(MalformedMarker):
        parse_regions(f'<!-- {legacy_marker} name="overview" kind="replaceable" -->\n')


def test_has_markers_recognizes_doc_prefix_only(tmp_path):
    document = tmp_path / "doc.md"
    document.write_text(
        '<!-- doc:region name="overview" kind="replaceable" -->\n'
        '<!-- /doc:region name="overview" -->\n',
        encoding="utf-8",
    )

    assert has_markers(document)


def test_parser_returns_empty_on_no_markers():
    assert parse_regions("# just plain markdown\n\nno markers here") == []


def test_parser_basic_region():
    raw = (
        RESEARCH_FRONTMATTER
        + '<!-- doc:region name="body" kind="replaceable" -->\nhello\n'
        + '<!-- /doc:region name="body" -->\n'
    )
    regions = parse_regions(raw)
    assert len(regions) == 1
    r = regions[0]
    assert r.name == "body"
    assert r.kind is RegionKind.REPLACEABLE
    assert r.open_line == 8
    assert r.close_line == 10
    assert r.content_start_line == 9
    assert r.content_end_line == 9
    assert r.extra_attrs == {}


def test_parser_optional_attrs_parsed():
    raw = (
        RESEARCH_FRONTMATTER
        + '<!-- doc:region name="body" kind="replaceable" verify="skip" verify_model="opus" -->\n'
        + "content\n"
        + '<!-- /doc:region name="body" -->\n'
    )
    regions = parse_regions(raw)
    assert regions[0].extra_attrs == {"verify": "skip", "verify_model": "opus"}


def test_parser_closing_kind_optional():
    raw = (
        '<!-- doc:region name="x" kind="replaceable" -->\n'
        "y\n"
        '<!-- /doc:region name="x" kind="replaceable" -->\n'
    )
    regions = parse_regions(raw)
    assert regions[0].name == "x"


def test_parser_rejects_bad_name_charset():
    raw = '<!-- doc:region name="Bad-Name" kind="replaceable" -->\n'
    with pytest.raises(MalformedMarker):
        parse_regions(raw)


def test_parser_rejects_unknown_kind():
    raw = '<!-- doc:region name="x" kind="bogus" -->\n'
    with pytest.raises(MalformedMarker):
        parse_regions(raw)


def test_parser_rejects_nested_regions():
    raw = (
        '<!-- doc:region name="outer" kind="replaceable" -->\n'
        '<!-- doc:region name="inner" kind="replaceable" -->\n'
        '<!-- /doc:region name="inner" -->\n'
        '<!-- /doc:region name="outer" -->\n'
    )
    with pytest.raises(NestedRegionError):
        parse_regions(raw)


def test_parser_rejects_missing_closing():
    raw = '<!-- doc:region name="oops" kind="replaceable" -->\nbody\n'
    with pytest.raises(MissingClosingMarker):
        parse_regions(raw)


def test_parser_rejects_mismatched_name():
    raw = '<!-- doc:region name="a" kind="replaceable" -->\n<!-- /doc:region name="b" -->\n'
    with pytest.raises(MismatchedRegionName):
        parse_regions(raw)


def test_parser_rejects_stray_close():
    raw = '<!-- /doc:region name="x" -->\n'
    with pytest.raises(MissingClosingMarker):
        parse_regions(raw)


def test_parser_rejects_loose_marker_outside_region():
    """A marker-looking line outside any open region must match strict format."""
    raw = '<!--   doc:region name="x" kind="replaceable"  -->\n'  # extra spaces
    with pytest.raises(MalformedMarker):
        parse_regions(raw)


def test_parser_canary_quoted_marker_in_content(tmp_path: Path):
    """Region content containing a literal marker string must not confuse the parser.

    Research reports sometimes quote marker syntax in their own findings.
    The parser must treat the inner quoted marker as content, not a new region.
    """
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "Here is an example marker that should be treated as content:\n"
        '`<!-- doc:region name="nested" kind="replaceable" -->`\n'
        '<!-- /doc:region name="body" -->\n'
    )
    regions = parse_regions(raw)
    assert len(regions) == 1
    assert regions[0].name == "body"


def test_parser_tolerates_fenced_code_block_with_marker_example():
    """F-01 fix: fenced code blocks containing marker syntax are content.

    The TASK-0 design doc itself contains fenced ```html blocks demonstrating
    the marker syntax. Pre-fix, the parser raised MalformedMarker on
    placeholder names like `<region-name>`. Post-fix, fenced-block content is
    treated as documentation, not parsed for markers.
    """
    raw = (
        "# Doc\n\n"
        "Marker format:\n\n"
        "```html\n"
        '<!-- doc:region name="<region-name>" kind="<region-kind>" -->\n'
        "<region content>\n"
        '<!-- /doc:region name="<region-name>" -->\n'
        "```\n\n"
        "End.\n"
    )
    # Should not raise; should return zero regions (no real markers outside fence)
    regions = parse_regions(raw)
    assert regions == []


def test_parser_tolerates_real_markers_outside_fenced_block_with_example_inside():
    """A real region wrapping a fenced code block that contains an example marker
    must produce exactly one region (the outer real one)."""
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "Example syntax:\n\n"
        "```html\n"
        '<!-- doc:region name="placeholder" kind="replaceable" -->\n'
        "...\n"
        '<!-- /doc:region name="placeholder" -->\n'
        "```\n\n"
        '<!-- /doc:region name="body" -->\n'
    )
    regions = parse_regions(raw)
    assert len(regions) == 1
    assert regions[0].name == "body"


def test_parser_closes_language_fence_with_different_language_tag():
    """A tagged closer must not swallow the region marker that follows it."""
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "```yaml\n"
        "key: value\n"
        "```text\n"
        '<!-- /doc:region name="body" -->\n'
    )

    regions = parse_regions(raw)

    assert [region.name for region in regions] == ["body"]


def test_parser_closes_bare_fence_and_ignores_inner_fence_in_four_backtick_outer_fence():
    """Keep bare fences and the intentional four-backtick outer-fence exclusion."""
    raw = (
        '<!-- doc:region name="bare" kind="replaceable" -->\n'
        "```\n"
        '<!-- doc:region name="example" kind="replaceable" -->\n'
        "```\n"
        '<!-- /doc:region name="bare" -->\n'
        "````markdown\n"
        "```html\n"
        '<!-- doc:region name="nested" kind="replaceable" -->\n'
        "```\n"
        "````\n"
        '<!-- doc:region name="after_outer" kind="replaceable" -->\n'
        '<!-- /doc:region name="after_outer" -->\n'
    )

    regions = parse_regions(raw)

    assert [region.name for region in regions] == ["bare", "after_outer"]


def test_parser_tolerates_multiline_html_comment_with_marker_example():
    """F-06 fix: marker syntax inside multi-line HTML comments is commentary."""
    raw = (
        "# Doc\n\n"
        "<!-- COMMENTARY:\n"
        '  Markers look like: <!-- doc:region name="foo" kind="replaceable" -->\n'
        "  followed by content, then the closing marker.\n"
        "-->\n\n"
        "Real content here.\n"
    )
    regions = parse_regions(raw)
    assert regions == []


def test_parser_tolerates_inner_fence_in_four_backtick_outer_fence():
    """The intentional four-backtick exclusion preserves inner fence tracking."""
    raw = (
        "# Doc\n\n"
        "Example doc structure:\n\n"
        "````text\n"
        "Some prose context.\n\n"
        "```html\n"
        '<!-- doc:region name="<placeholder>" kind="<placeholder>" -->\n'
        "```\n\n"
        "More prose.\n"
        "````\n"
    )
    regions = parse_regions(raw)
    assert regions == []


def test_parser_handles_multi_region_doc():
    raw = (
        '<!-- doc:region name="alpha" kind="replaceable" -->\n'
        "A\n"
        '<!-- /doc:region name="alpha" -->\n'
        "\n"
        '<!-- doc:region name="beta" kind="append_only" -->\n'
        "B1\n"
        "B2\n"
        '<!-- /doc:region name="beta" -->\n'
    )
    regions = parse_regions(raw)
    assert [r.name for r in regions] == ["alpha", "beta"]
    assert [r.kind for r in regions] == [RegionKind.REPLACEABLE, RegionKind.APPEND_ONLY]


def test_parser_nested_three_backtick_fence_with_fake_marker_preserves_following_region():
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "Worked example:\n"
        "```markdown\n"
        "Example nested block:\n"
        "```html\n"
        '<!-- doc:region name="fake_example" kind="replaceable" -->\n'
        '<!-- /doc:region name="fake_example" -->\n'
        "```\n"
        "```\n"
        '<!-- /doc:region name="body" -->\n'
        "\n"
        '<!-- doc:region name="audit_log" kind="append_only" -->\n'
        "- Round 1\n"
        '<!-- /doc:region name="audit_log" -->\n'
    )
    regions = parse_regions(raw)
    assert [r.name for r in regions] == ["body", "audit_log"]


def test_parser_multiple_nested_three_backtick_fences_preserve_following_region():
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "```markdown\n"
        "```gherkin\n"
        "Given something\n"
        "```\n"
        "```json\n"
        '{"example": "<!-- doc:region name=\\"bad\\" kind=\\"bogus\\" -->"}\n'
        "```\n"
        "```\n"
        '<!-- /doc:region name="body" -->\n'
        '<!-- doc:region name="audit_log" kind="append_only" -->\n'
        "- Round 1\n"
        '<!-- /doc:region name="audit_log" -->\n'
    )
    regions = parse_regions(raw)
    assert [r.name for r in regions] == ["body", "audit_log"]


def test_parser_unclosed_fence_swallowing_region_raises_malformed_marker():
    raw = (
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "ok\n"
        '<!-- /doc:region name="body" -->\n'
        "\n"
        "```markdown\n"
        "unclosed example\n"
        '<!-- doc:region name="audit_log" kind="append_only" -->\n'
        "- Round 1\n"
        '<!-- /doc:region name="audit_log" -->\n'
    )
    with pytest.raises(MalformedMarker, match="unclosed fenced code block"):
        parse_regions(raw)


# ---------------------------------------------------------------------------
# write_region — markers path
# ---------------------------------------------------------------------------


def _make_research_doc(tmp_path: Path) -> Path:
    """Build a marked research doc covering all 5 v1.0.0 regions."""
    doc = (
        RESEARCH_FRONTMATTER + '<!-- doc:region name="context" kind="immutable" -->\n'
        "Original context — frozen.\n"
        '<!-- /doc:region name="context" -->\n'
        "\n"
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "Initial body content.\n"
        '<!-- /doc:region name="body" -->\n'
        "\n"
        '<!-- doc:region name="ambiguous_items" kind="replaceable" -->\n'
        "(none yet)\n"
        '<!-- /doc:region name="ambiguous_items" -->\n'
        "\n"
        '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->\n'
        "Original prompt — frozen.\n"
        '<!-- /doc:region name="appendix_research_prompt" -->\n'
        "\n"
        '<!-- doc:region name="run_history" kind="append_only" -->\n'
        "### Run 1 — initial\n"
        '<!-- /doc:region name="run_history" -->\n'
    )
    path = tmp_path / "doc.md"
    path.write_text(doc, encoding="utf-8")
    return path


def test_write_region_replaceable_overwrites_only_that_region(tmp_path):
    path = _make_research_doc(tmp_path)
    result = write_region(path, "body", "Updated body.\n", mode="refine")
    assert result.strategy == "markers"
    assert result.kind_applied is RegionKind.REPLACEABLE
    raw = path.read_text(encoding="utf-8")
    # body replaced
    assert "Updated body." in raw
    assert "Initial body content." not in raw
    # other regions untouched
    assert "Original context — frozen." in raw
    assert "Original prompt — frozen." in raw
    assert "### Run 1 — initial" in raw


def test_write_region_immutable_raises_kind_violation(tmp_path):
    path = _make_research_doc(tmp_path)
    with pytest.raises(KindViolation):
        write_region(path, "context", "trying to overwrite immutable", mode="refine")
    with pytest.raises(KindViolation):
        write_region(path, "appendix_research_prompt", "nope", mode="refine")


def test_write_region_append_only_requires_existing_prefix(tmp_path):
    path = _make_research_doc(tmp_path)
    # Read existing run_history content
    existing = "### Run 1 — initial\n"
    new = existing + "### Run 2 — refine\n"
    result = write_region(path, "run_history", new, mode="refine")
    assert result.strategy == "markers"
    assert result.kind_applied is RegionKind.APPEND_ONLY
    raw = path.read_text(encoding="utf-8")
    assert "### Run 1 — initial" in raw
    assert "### Run 2 — refine" in raw

    # Replacing the prefix → KindViolation
    with pytest.raises(KindViolation):
        write_region(path, "run_history", "different start\n", mode="refine")


def test_write_region_unknown_region_raises_region_not_found(tmp_path):
    path = _make_research_doc(tmp_path)
    with pytest.raises(RegionNotFound):
        write_region(path, "nonexistent", "x")


def test_write_region_unknown_template_version_raises(tmp_path):
    doc = (
        """---
title: x
category: research
template_version: "research-99.0.0"
---
"""
        '<!-- doc:region name="body" kind="replaceable" -->\nbody\n'
        '<!-- /doc:region name="body" -->\n'
    )
    path = tmp_path / "bad.md"
    path.write_text(doc, encoding="utf-8")
    with pytest.raises(UnknownTemplateVersion):
        write_region(path, "body", "x")


def test_get_registry_for_doc_hyphenated_kind_resolves_version(tmp_path):
    """TASK-0 regression: a kind whose name contains a hyphen (fable-prompt) must resolve
    its version from `<kind>-<version>` — the old split('-', 1) took the FIRST hyphen and
    produced version='prompt-1.0.0', yielding a bogus 'fable-prompt-prompt-1.0.0' lookup."""
    from aido.doc_contract.region_writer import get_registry_for_doc

    raw = (
        "---\n"
        "title: x\n"
        "category: fable-prompt\n"
        'template_version: "fable-prompt-1.0.0"\n'
        "---\n\n"
        '<!-- doc:region name="body" kind="replaceable" -->\nbody\n'
        '<!-- /doc:region name="body" -->\n'
    )
    registry = get_registry_for_doc(raw)
    assert registry.doc_kind == "fable-prompt"


# ---------------------------------------------------------------------------
# ModeDependentKind dispatch in write_region (synthetic registry)
# ---------------------------------------------------------------------------


def test_mode_dependent_kind_dispatch_via_write_region(monkeypatch, tmp_path):
    """Synthetic doc kind whose `body` region is REPLACEABLE pending / IMMUTABLE locked.

    Confirms write_region's resolve(mode) dispatch flows through ModeDependentKind.
    Phase 1 deliverable per design § F-CV-1 + parity AC #7.
    """
    synthetic_registry = RegionRegistry(
        doc_kind="synthtest",
        regions={
            "body": ModeDependentKind(
                default=RegionKind.REPLACEABLE,
                modes={"locked": RegionKind.IMMUTABLE},
            )
        },
    )

    def fake_loader(kind, version):
        assert (kind, version) == ("synthtest", "1.0.0")
        return synthetic_registry

    monkeypatch.setitem(
        _registry_module._REGISTRY_TABLE,
        ("synthtest", "1.0.0"),
        lambda: synthetic_registry,
    )

    doc = (
        """---
title: x
category: synthtest
template_version: "1.0.0"
---
"""
        '<!-- doc:region name="body" kind="replaceable" -->\ninit\n'
        '<!-- /doc:region name="body" -->\n'
    )
    path = tmp_path / "x.md"
    path.write_text(doc, encoding="utf-8")

    # default mode (None) → REPLACEABLE — write succeeds
    result = write_region(path, "body", "updated\n", mode=None)
    assert result.kind_applied is RegionKind.REPLACEABLE

    # mode='locked' → IMMUTABLE — write raises KindViolation
    with pytest.raises(KindViolation):
        write_region(path, "body", "should fail\n", mode="locked")

    # mode='pending' (unknown key) → falls back to default REPLACEABLE
    result = write_region(path, "body", "updated again\n", mode="pending")
    assert result.kind_applied is RegionKind.REPLACEABLE


# ---------------------------------------------------------------------------
# Marker-less docs → hard block (no legacy fallback; rip-out done in T-1.6
# until a reader needs it.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "doc",
    [
        # TASK-0 stub
        "# Topic\n\n<!-- Research output appended here by aido run -->\n\n## Appendix\n",
        # ## Findings header
        "# Topic\n\n## Findings\nOld content.\n\n## Appendix\nfooter.\n",
        # ## Appendix: present, no marker
        "# Topic\n\nSome text.\n\n## Appendix: Research Prompt\n\nfooter.\n",
        # No recognized structure
        "Just some plain text.\n",
    ],
    ids=["aido_marker_stub", "findings_header", "appendix_only", "no_structure"],
)
def test_unmarked_docs_raise_region_markers_absent_with_escalating_message(tmp_path, doc):
    """Every unmarked doc shape that legacy fallback used to handle now hard-blocks.

    Phase 4 cutover semantics shipped early per T-1.6: no legacy fallback path
    exists. The error message escalates the recommended fix from single-doc →
    project → machine-wide so callers know exactly which `aido migrate-*` to run.
    """
    path = tmp_path / "unmarked.md"
    path.write_text(doc, encoding="utf-8")
    with pytest.raises(RegionMarkersAbsent) as exc:
        write_region(path, "body", "synthesis content")
    msg = str(exc.value)
    assert "aido migrate-doc" in msg
    assert "aido migrate-docs" in msg
    assert "aido migrate-all-projects" in msg
    assert "hard blocker" in msg.lower()
    # File must not have been mutated
    assert path.read_text(encoding="utf-8") == doc


# ---------------------------------------------------------------------------
# Atomic write — interrupted .tmp leaves original intact
# ---------------------------------------------------------------------------


def test_atomic_write_truncated_tmp_leaves_original_intact(tmp_path, monkeypatch):
    """Simulate interrupted write: original file must survive even if .tmp is truncated."""
    path = tmp_path / "doc.md"
    original = "ORIGINAL CONTENT — must survive\n"
    path.write_text(original, encoding="utf-8")

    # Monkey-patch os.replace to raise after writing .tmp — simulates a crash before rename.
    original_replace = os.replace

    def explode_replace(src, dst):
        raise OSError("simulated crash after .tmp written")

    monkeypatch.setattr(os, "replace", explode_replace)

    # Direct call to the internal helper — write_region requires markers, so test the primitive.
    with pytest.raises(OSError):
        _writer_module.atomic_write(path, "would have been new content\n")

    monkeypatch.setattr(os, "replace", original_replace)

    # Original content intact
    assert path.read_text(encoding="utf-8") == original


# ---------------------------------------------------------------------------
# update_frontmatter_field
# ---------------------------------------------------------------------------


def test_update_frontmatter_field_replace_existing(tmp_path):
    doc = "---\ntitle: x\nstatus: draft\nsource: y\n---\n\nbody\n"
    path = tmp_path / "fm.md"
    path.write_text(doc, encoding="utf-8")
    result = update_frontmatter_field(path, "status", "complete")
    assert result.strategy == "frontmatter_field_update"
    assert "status: complete" in path.read_text(encoding="utf-8")


def test_update_frontmatter_field_idempotent_noop(tmp_path):
    doc = "---\ntitle: x\nstatus: complete\n---\n"
    path = tmp_path / "fm.md"
    path.write_text(doc, encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    result = update_frontmatter_field(path, "status", "complete")
    assert result.strategy == "noop"
    assert result.bytes_changed == 0
    assert path.read_text(encoding="utf-8") == before


def test_update_frontmatter_field_insert_after(tmp_path):
    doc = "---\ntitle: x\nstatus: draft\nsource: y\n---\n"
    path = tmp_path / "fm.md"
    path.write_text(doc, encoding="utf-8")
    update_frontmatter_field(path, "registry_id", "R-9", insert_after="source")
    raw = path.read_text(encoding="utf-8")
    src_pos = raw.index("source: y")
    reg_pos = raw.index("registry_id: R-9")
    assert src_pos < reg_pos
    # registry_id appears on the immediately-next line
    assert "source: y\nregistry_id: R-9" in raw


def test_update_frontmatter_field_insert_after_missing_anchor(tmp_path):
    doc = "---\ntitle: x\n---\n"
    path = tmp_path / "fm.md"
    path.write_text(doc, encoding="utf-8")
    result = update_frontmatter_field(path, "registry_id", "R-9", insert_after="source")
    assert result.warning is not None
    assert "registry_id: R-9" in path.read_text(encoding="utf-8")


def test_update_frontmatter_field_no_frontmatter_raises(tmp_path):
    path = tmp_path / "no_fm.md"
    path.write_text("# no frontmatter\n", encoding="utf-8")
    with pytest.raises(DocKindUnknown):
        update_frontmatter_field(path, "status", "complete")


# ---------------------------------------------------------------------------
# Helper queries (has_markers / region_names / immutable_regions / etc.)
# ---------------------------------------------------------------------------


def test_has_markers_yes_and_no(tmp_path):
    yes = _make_research_doc(tmp_path)
    no_path = tmp_path / "no.md"
    no_path.write_text("plain\n", encoding="utf-8")
    assert has_markers(yes) is True
    assert has_markers(no_path) is False


def test_region_names_returns_in_order(tmp_path):
    path = _make_research_doc(tmp_path)
    assert region_names(path) == [
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "run_history",
    ]


def test_immutable_and_mutable_regions_partition(tmp_path):
    path = _make_research_doc(tmp_path)
    immutables = set(immutable_regions(path))
    mutables = set(mutable_regions(path))
    assert immutables == {"context", "appendix_research_prompt"}
    assert mutables == {"body", "ambiguous_items", "run_history"}


def test_is_stub_via_frontmatter_signal_not_body_heuristic(tmp_path):
    # TASK-0: is_stub keys off the authoritative frontmatter signal
    # (status: stub / stub: true), NOT a body-content heuristic. The same
    # empty-regions doc is a stub WITH the signal and NOT a stub without it.
    body = (
        '<!-- doc:region name="context" kind="immutable" -->\n'
        "(none yet)\n"
        '<!-- /doc:region name="context" -->\n'
        "\n"
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "\n"
        '<!-- /doc:region name="body" -->\n'
        "\n"
        '<!-- doc:region name="run_history" kind="append_only" -->\n'
        "\n"
        '<!-- /doc:region name="run_history" -->\n'
    )
    # status: stub → stub.
    stub_doc = (
        '---\ntitle: "X"\ncategory: research\nstatus: stub\ntemplate_version: "research-1.0.0"\n---\n\n'
        + body
    )
    p1 = tmp_path / "stub.md"
    p1.write_text(stub_doc, encoding="utf-8")
    assert is_stub(p1) is True

    # Same empty regions but status: complete, no sentinel → NOT a stub
    # (the removed body heuristic would have wrongly called this a stub).
    complete_doc = RESEARCH_FRONTMATTER + body
    p2 = tmp_path / "complete.md"
    p2.write_text(complete_doc, encoding="utf-8")
    assert is_stub(p2) is False


def test_is_stub_returns_false_when_body_has_content(tmp_path):
    path = _make_research_doc(tmp_path)
    assert is_stub(path) is False


# ---------------------------------------------------------------------------
# switch_region_kind (REPLACEABLE → IMMUTABLE transition for finalize_draft)
# ---------------------------------------------------------------------------


def test_switch_region_kind_flips_marker_in_place(monkeypatch, tmp_path):
    """The finalize_draft flow uses switch_region_kind to lock a region after promotion.

    Use a synthetic ModeDependentKind registry so the kind genuinely depends on mode —
    matching the N-CV-1 mapping in the design doc.
    """
    synthetic_registry = RegionRegistry(
        doc_kind="finalizable",
        regions={
            "prompt": ModeDependentKind(
                default=RegionKind.REPLACEABLE,
                modes={"finalized": RegionKind.IMMUTABLE},
            )
        },
    )
    monkeypatch.setitem(
        _registry_module._REGISTRY_TABLE,
        ("finalizable", "1.0.0"),
        lambda: synthetic_registry,
    )

    doc = (
        """---
title: x
category: finalizable
template_version: "1.0.0"
---
"""
        '<!-- doc:region name="prompt" kind="replaceable" verify="skip" -->\n'
        "draft text\n"
        '<!-- /doc:region name="prompt" -->\n'
    )
    path = tmp_path / "draft.md"
    path.write_text(doc, encoding="utf-8")

    # Default mode → REPLACEABLE, write succeeds
    write_region(path, "prompt", "interim draft\n")

    # Flip the marker to IMMUTABLE (finalize step)
    result = switch_region_kind(path, "prompt", RegionKind.IMMUTABLE)
    assert result.kind_applied is RegionKind.IMMUTABLE
    raw = path.read_text(encoding="utf-8")
    assert '<!-- doc:region name="prompt" kind="immutable" verify="skip" -->' in raw

    # After flip + finalized mode, write must raise KindViolation
    with pytest.raises(KindViolation):
        write_region(path, "prompt", "should fail\n", mode="finalized")


def test_write_region_no_trailing_newline_at_eof(tmp_path):
    """I-11: write_region on a file with no trailing newline must not corrupt marker structure."""
    doc = tmp_path / "notail.md"
    content = (
        RESEARCH_FRONTMATTER
        + '<!-- doc:region name="context" kind="immutable" -->\n'
        + "context\n"
        + '<!-- /doc:region name="context" -->\n'
        + '<!-- doc:region name="body" kind="replaceable" -->\n'
        + "body\n"
        + '<!-- /doc:region name="body" -->'  # no trailing \n
    )
    doc.write_bytes(content.encode("utf-8"))  # no trailing newline

    result = write_region(doc, "body", "new body content\n", mode="update")
    assert result.strategy == "markers"

    from aido.doc_contract import parse_regions

    final = doc.read_text(encoding="utf-8")
    regions = parse_regions(final)
    names = [r.name for r in regions]
    assert "context" in names
    assert "body" in names
    # Body content replaced
    assert "new body content" in final
    assert "body\n" not in final or "new body" in final


# ---------------------------------------------------------------------------
# ensure_report_markers_or_raise — pre-flight guard (#106 marker-less stub crash)
# ---------------------------------------------------------------------------


class TestEnsureReportMarkersOrRaise:
    """Long-running report-writing commands (research/fix/implement) must fail
    fast at launch on a marker-less target doc, instead of crashing in
    write_region at commit time with the synthesis trapped in the checkpoint.
    Detection is shared with write_region (parse_regions)."""

    _MARKERED = (
        "---\ntitle: t\n---\n\n"
        '<!-- doc:region name="body" kind="replaceable" -->\n'
        "## Body\n\ncontent\n"
        '<!-- /doc:region name="body" -->\n'
    )

    def test_raises_on_existing_markerless_nonempty_doc(self, tmp_path):
        from aido.doc_contract.region_writer import ensure_report_markers_or_raise

        doc = tmp_path / "stub.md"
        doc.write_text("---\nstatus: stub\n---\n\n# Title\n\nbody, no markers\n", encoding="utf-8")
        with pytest.raises(RegionMarkersAbsent) as exc_info:
            ensure_report_markers_or_raise(doc)
        # Carries the actionable migrate guidance (same message as write_region).
        assert "aido migrate-doc" in str(exc_info.value)

    def test_silent_on_markered_doc(self, tmp_path):
        from aido.doc_contract.region_writer import ensure_report_markers_or_raise

        doc = tmp_path / "ok.md"
        doc.write_text(self._MARKERED, encoding="utf-8")
        ensure_report_markers_or_raise(doc)  # must not raise

    def test_silent_on_nonexistent_path(self, tmp_path):
        from aido.doc_contract.region_writer import ensure_report_markers_or_raise

        ensure_report_markers_or_raise(tmp_path / "does-not-exist.md")  # must not raise

    def test_silent_on_empty_file(self, tmp_path):
        from aido.doc_contract.region_writer import ensure_report_markers_or_raise

        doc = tmp_path / "empty.md"
        doc.write_text("   \n", encoding="utf-8")
        ensure_report_markers_or_raise(doc)  # whitespace-only → treated as empty, no raise

    def test_accepts_str_path(self, tmp_path):
        from aido.doc_contract.region_writer import ensure_report_markers_or_raise

        doc = tmp_path / "stub.md"
        doc.write_text("# no markers here\n", encoding="utf-8")
        with pytest.raises(RegionMarkersAbsent):
            ensure_report_markers_or_raise(str(doc))
