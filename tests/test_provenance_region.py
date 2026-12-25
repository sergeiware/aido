"""Tests for the research-1.1.0 provenance region + migration (TASK-0 T-06)."""

from __future__ import annotations

from aido.cli_doc_contract import (
    _build_research_markers,
    _migrate_one,
    _upgrade_research_to_1_1_0,
)
from aido.doc_contract.region_registry import (
    RegionKind,
    current_version,
    known_versions,
    load_registry,
)

# A minimal already-markered research-1.0.0 doc (the shape migrate-doc produced
# before TASK-0): has region markers, declares 1.0.0, lacks appendix_provenance.
_MARKERED_1_0_0 = """\
---
title: "X"
category: research
tags: [research]
status: complete
source: "m-d"
template_version: "research-1.0.0"
---

<!-- doc:region name="context" kind="immutable" -->

## Context

(none)

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

## Findings

body text

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

prompt

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""

_UNMARKERED = """\
---
title: "X"
category: research
tags: [research]
status: complete
source: "m-d"
---

## Context

framing

## Findings

body

## Appendix: Research Prompt

prompt

## Run History
"""


class TestRegistry:
    def test_1_1_0_has_provenance_region(self):
        reg = load_registry("research", "1.1.0")
        assert reg.regions["appendix_provenance"] == RegionKind.REPLACEABLE

    def test_1_0_0_lacks_provenance_region(self):
        reg = load_registry("research", "1.0.0")
        assert "appendix_provenance" not in reg.regions

    def test_1_0_0_still_loadable_backcompat(self):
        # Existing 1.0.0 docs declare research-1.0.0 and must still resolve.
        assert load_registry("research", "1.0.0") is not None
        assert known_versions("research") == ["1.0.0", "1.1.0", "1.2.0"]

    def test_current_research_version_is_1_2_0(self):
        # TASK-0 bumped the research default to 1.2.0 (APA footnote Sources).
        assert current_version("research") == "1.2.0"
        assert current_version("plan") == "1.0.0"  # others unchanged

    def test_1_2_0_schema_matches_1_1_0(self):
        # TASK-0 is a content-only convention change: the region schema is
        # identical to 1.1.0 (Sources content moved to APA footnote defs).
        reg_120 = load_registry("research", "1.2.0")
        reg_110 = load_registry("research", "1.1.0")
        assert reg_120.regions == reg_110.regions
        assert reg_120.regions["appendix_provenance"] == RegionKind.REPLACEABLE


class TestUpgradeInPlace:
    def test_adds_region_and_bumps_version(self):
        new_raw, msg = _upgrade_research_to_1_1_0(_MARKERED_1_0_0)
        assert 'name="appendix_provenance"' in new_raw
        assert "research-1.1.0" in new_raw
        assert "research-1.0.0" not in new_raw
        # provenance region precedes run_history
        assert new_raw.index('name="appendix_provenance"') < new_raw.index('name="run_history"')
        assert "upgraded" in msg

    def test_idempotent(self):
        once, _ = _upgrade_research_to_1_1_0(_MARKERED_1_0_0)
        twice, msg = _upgrade_research_to_1_1_0(once)
        assert twice == ""  # no change
        assert "already" in msg

    def test_missing_run_history_returns_empty(self):
        no_rh = _MARKERED_1_0_0.replace(
            '<!-- doc:region name="run_history" kind="append_only" -->', ""
        )
        new_raw, msg = _upgrade_research_to_1_1_0(no_rh)
        assert new_raw == ""
        assert "run_history" in msg

    def test_upgraded_doc_parses(self):
        from aido.doc_contract.region_writer import parse_regions

        new_raw, _ = _upgrade_research_to_1_1_0(_MARKERED_1_0_0)
        parse_regions(new_raw)  # must not raise


class TestBuildResearchMarkersFresh:
    def test_includes_provenance_and_1_1_0(self):
        new_raw, msg = _build_research_markers(_UNMARKERED)
        assert msg == "ok"
        assert 'name="appendix_provenance"' in new_raw
        assert "research-1.1.0" in new_raw
        assert new_raw.index('name="appendix_provenance"') < new_raw.index('name="run_history"')


class TestMigrateOneUpgrade:
    def test_markered_1_0_0_doc_is_upgraded(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text(_MARKERED_1_0_0, encoding="utf-8")
        status, msg = _migrate_one(p, apply=True)
        assert status == "migrated"
        upgraded = p.read_text()
        assert 'name="appendix_provenance"' in upgraded
        assert "research-1.1.0" in upgraded

    def test_already_1_1_0_doc_is_skipped(self, tmp_path):
        p = tmp_path / "doc.md"
        upgraded, _ = _upgrade_research_to_1_1_0(_MARKERED_1_0_0)
        p.write_text(upgraded, encoding="utf-8")
        status, _ = _migrate_one(p, apply=True)
        assert status == "already_migrated"

    def test_unmarkered_doc_migrates_to_1_1_0(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text(_UNMARKERED, encoding="utf-8")
        status, _ = _migrate_one(p, apply=True)
        assert status == "migrated"
        out = p.read_text()
        assert 'name="appendix_provenance"' in out
        assert "research-1.1.0" in out
