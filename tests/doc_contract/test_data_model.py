"""Tests for aido.doc_contract data model (T-1.1 + T-1.7).

Covers:
- RegionKind enum values
- ModeDependentKind.resolve() dispatch
- RegionRegistry lookup (literal + pattern)
- load_registry() for all 6 v1.0.0 kinds
- Exception classes raisable
- known_versions / known_kinds discovery
"""

from __future__ import annotations

import pytest

from aido.doc_contract import (
    CURRENT_VERSION,
    DocContractError,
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
    known_kinds,
    known_versions,
    load_registry,
    resolve_kind,
)


def test_region_kind_values():
    assert RegionKind.REPLACEABLE.value == "replaceable"
    assert RegionKind.APPEND_ONLY.value == "append_only"
    assert RegionKind.IMMUTABLE.value == "immutable"
    assert RegionKind.GENERATED.value == "generated"
    assert [k.value for k in RegionKind] == [
        "replaceable",
        "append_only",
        "immutable",
        "generated",
    ]


def test_mode_dependent_kind_default():
    mdk = ModeDependentKind(default=RegionKind.REPLACEABLE)
    assert mdk.resolve(None) is RegionKind.REPLACEABLE
    assert mdk.resolve("any_unknown_mode") is RegionKind.REPLACEABLE


def test_mode_dependent_kind_dispatch():
    mdk = ModeDependentKind(
        default=RegionKind.REPLACEABLE,
        modes={"approved": RegionKind.IMMUTABLE, "frozen": RegionKind.IMMUTABLE},
    )
    assert mdk.resolve(None) is RegionKind.REPLACEABLE
    assert mdk.resolve("pending") is RegionKind.REPLACEABLE
    assert mdk.resolve("approved") is RegionKind.IMMUTABLE
    assert mdk.resolve("frozen") is RegionKind.IMMUTABLE


def test_resolve_kind_flat_entry_ignores_mode():
    assert resolve_kind(RegionKind.REPLACEABLE, None) is RegionKind.REPLACEABLE
    assert resolve_kind(RegionKind.REPLACEABLE, "approved") is RegionKind.REPLACEABLE
    assert resolve_kind(RegionKind.IMMUTABLE, "approved") is RegionKind.IMMUTABLE


def test_region_registry_lookup_literal():
    reg = RegionRegistry(
        doc_kind="x",
        regions={"alpha": RegionKind.REPLACEABLE, "beta": RegionKind.IMMUTABLE},
    )
    assert reg.lookup("alpha") is RegionKind.REPLACEABLE
    assert reg.lookup("beta") is RegionKind.IMMUTABLE
    assert reg.lookup("nope") is None


def test_region_registry_lookup_pattern():
    pattern_kind = ModeDependentKind(default=RegionKind.REPLACEABLE)
    reg = RegionRegistry(
        doc_kind="audit",
        regions={"scope": RegionKind.REPLACEABLE},
        patterns={r"^round_\d+_findings$": pattern_kind},
    )
    assert reg.lookup("scope") is RegionKind.REPLACEABLE
    assert reg.lookup("round_1_findings") is pattern_kind
    assert reg.lookup("round_42_findings") is pattern_kind
    # Literal takes precedence over pattern when both could match.
    assert reg.lookup("notexisting") is None


def _has_goal_registry() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("aido.doc_contract.registries.goal._1_0_0") is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.parametrize(
    "kind",
    [
        "research",
        "plan",
        "design",
        "audit",
        "bug",
        "procedure",
        # New Doc Kinds extension (TASK-0, D13/D16):
        "analysis",
        "handoff",
        "tool",
        "test",
        # TASK-0:
        "spec",
        # TASK-0:
        "docket",
        # TASK-0:
        "fable-prompt",
        # TASK-0:
        "goal",
        # TASK-0 T-2.1:
        "loop-contract",
    ],
)
def test_load_registry_all_kinds_v100(kind):
    if kind == "goal" and not _has_goal_registry():
        pytest.skip("goal registry is not included in the public distribution")
    registry = load_registry(kind, "1.0.0")
    assert registry.doc_kind == kind
    assert len(registry.regions) > 0 or len(registry.patterns) > 0


def test_load_registry_unknown_version_raises():
    with pytest.raises(UnknownTemplateVersion):
        load_registry("research", "2.0.0")


def test_load_registry_unknown_kind_raises():
    with pytest.raises(UnknownTemplateVersion):
        load_registry("nonexistent_kind", "1.0.0")


def test_known_versions_research():
    # TASK-0 added 1.1.0; TASK-0 added 1.2.0 (APA footnote Sources).
    assert known_versions("research") == ["1.0.0", "1.1.0", "1.2.0"]


def test_known_versions_unknown_kind_empty():
    assert known_versions("nonexistent") == []


def test_known_kinds_includes_all_fifteen():
    kinds = known_kinds()
    expected = {
        "research",
        "plan",
        "design",
        "audit",
        "bug",
        "procedure",
        # New Doc Kinds extension:
        "analysis",
        "handoff",
        "tool",
        "test",
        # TASK-0:
        "spec",
        # TASK-0:
        "docket",
        # TASK-0:
        "fable-prompt",
        # TASK-0:
        "goal",
        # TASK-0 T-2.1:
        "loop-contract",
    }
    if not _has_goal_registry():
        expected.discard("goal")
    assert set(kinds) == expected
    assert len(kinds) == len(expected)


@pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
def test_spec_kind_registered(version):
    """TASK-0: both versions of the spec doc kind have the 3 canonical regions."""
    assert "spec" in known_kinds()
    assert known_versions("spec") == ["1.0.0", "2.0.0"]
    registry = load_registry("spec", version)
    assert registry.doc_kind == "spec"
    assert set(registry.regions.keys()) == {"overview", "spec", "approval_log"}


def test_docket_kind_registered():
    """TASK-0: docket is registered at 1.0.0 with its three canonical regions."""
    assert "docket" in known_kinds()
    assert known_versions("docket") == ["1.0.0"]
    registry = load_registry("docket", "1.0.0")
    assert registry.doc_kind == "docket"
    assert registry.regions == {
        "review_queue": RegionKind.REPLACEABLE,
        "autonomous_batch": RegionKind.REPLACEABLE,
        "provenance_log": RegionKind.APPEND_ONLY,
    }


def test_fable_prompt_kind_registered():
    """TASK-0: fable-prompt registered at 1.0.0 with the 4 regions the canonical STUB declares."""
    assert "fable-prompt" in known_kinds()
    assert known_versions("fable-prompt") == ["1.0.0"]
    registry = load_registry("fable-prompt", "1.0.0")
    assert registry.doc_kind == "fable-prompt"
    assert set(registry.regions.keys()) == {
        "context",
        "body",
        "appendix_subagent_frontmatter",
        "run_history",
    }


def test_goal_kind_registered():
    """TASK-0: the markerless canonical STUB is one replaceable body region."""
    if not _has_goal_registry():
        assert "goal" not in known_kinds()
        pytest.skip("goal registry is not included in the public distribution")
    assert "goal" in known_kinds()
    assert known_versions("goal") == ["1.0.0"]
    registry = load_registry("goal", "1.0.0")
    assert registry.doc_kind == "goal"
    assert registry.regions == {"body": RegionKind.REPLACEABLE}


def test_current_version_constant():
    assert CURRENT_VERSION == "1.0.0"


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_class",
    [
        DocKindUnknown,
        KindViolation,
        MalformedMarker,
        MismatchedRegionName,
        MissingClosingMarker,
        NestedRegionError,
        RegionMarkersAbsent,
        RegionNotFound,
        UnknownTemplateVersion,
    ],
)
def test_exception_inherits_from_base(exc_class):
    """Every doc_contract exception is catchable as DocContractError."""
    with pytest.raises(DocContractError):
        raise exc_class("test")


def test_research_registry_v100_shape():
    """Research v1.0.0 contains the regions the design doc names + draft-stub addition.

    `prompt_draft` is REPLACEABLE — only present in `aido draft research` stubs;
    `appendix_research_prompt` is ModeDependentKind so finalize_draft_node can
    copy the prompt into it once (mode="draft") and subsequent default-mode
    writes raise KindViolation.
    """
    registry = load_registry("research", "1.0.0")
    assert set(registry.regions.keys()) == {
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "prompt_draft",
        "run_history",
    }
    assert registry.regions["context"] is RegionKind.IMMUTABLE
    assert registry.regions["body"] is RegionKind.REPLACEABLE
    assert registry.regions["ambiguous_items"] is RegionKind.REPLACEABLE
    assert registry.regions["run_history"] is RegionKind.APPEND_ONLY
    assert registry.regions["prompt_draft"] is RegionKind.REPLACEABLE
    appendix = registry.regions["appendix_research_prompt"]
    assert isinstance(appendix, ModeDependentKind)
    assert appendix.resolve(None) is RegionKind.IMMUTABLE
    assert appendix.resolve("draft") is RegionKind.REPLACEABLE
    # Once finalized (any other mode), it returns to IMMUTABLE
    assert appendix.resolve("finalized") is RegionKind.IMMUTABLE


def test_plan_registry_v100_decisions_flat_replaceable():
    """Plan v1.0.0 decisions is flat REPLACEABLE — no approval freeze (D14 'middle')."""
    registry = load_registry("plan", "1.0.0")
    decisions = registry.regions["decisions"]
    # D14 'middle' dropped the ModeDependentKind approval-freeze on plan/design decisions.
    assert not isinstance(decisions, ModeDependentKind)
    assert decisions is RegionKind.REPLACEABLE
    # Stays REPLACEABLE under every mode, including the former-freeze "approved".
    assert resolve_kind(decisions, None) is RegionKind.REPLACEABLE
    assert resolve_kind(decisions, "pending") is RegionKind.REPLACEABLE
    assert resolve_kind(decisions, "approved") is RegionKind.REPLACEABLE


def test_design_registry_v100_decisions_flat_replaceable():
    """Design v1.0.0 decisions mirrors plan: flat REPLACEABLE, no approval freeze (D14 'middle')."""
    registry = load_registry("design", "1.0.0")
    decisions = registry.regions["decisions"]
    assert not isinstance(decisions, ModeDependentKind)
    assert decisions is RegionKind.REPLACEABLE
    assert resolve_kind(decisions, "approved") is RegionKind.REPLACEABLE


def test_audit_registry_v100_pattern_dispatch():
    """Audit registry resolves round_{N}_findings + round_{N}_resolution patterns."""
    registry = load_registry("audit", "1.0.0")
    for region_name in ["round_1_findings", "round_2_findings", "round_99_resolution"]:
        entry = registry.lookup(region_name)
        assert isinstance(entry, ModeDependentKind), region_name
        assert entry.resolve(None) is RegionKind.REPLACEABLE
        assert entry.resolve("committed") is RegionKind.IMMUTABLE
    # Non-matching round patterns
    assert registry.lookup("round_x_findings") is None
    assert registry.lookup("round_1_unknownsuffix") is None
