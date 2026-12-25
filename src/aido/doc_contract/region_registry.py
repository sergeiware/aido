"""Region registry data model for the structured-doc mutation contract.

Four region kinds (D2 — `enrichable` was dropped Round 2):

- REPLACEABLE — writer overwrites region contents entirely.
- APPEND_ONLY — writer can only add to the end; existing content frozen byte-for-byte.
- IMMUTABLE  — no writes permitted.
- GENERATED  — a designated machine generator regenerates the whole region; it is
  not user-editable.

ModeDependentKind wraps a region whose kind depends on the active mode
(e.g. decisions REPLACEABLE while pending, IMMUTABLE after approval).
write_region resolves the kind via `.resolve(mode)` on every call from Phase 1.

Per-doc-kind registries live in `registries/<kind>/<X_Y_Z>.py`.
The hardcoded loader currently knows only `research-1.0.0`; any other declared
template_version raises UnknownTemplateVersion. Multi-version dispatch is
deferred to TASK-0.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Literal

from .exceptions import UnknownTemplateVersion


class RegionKind(Enum):
    """The region kinds a document writer can encounter."""

    REPLACEABLE = "replaceable"
    APPEND_ONLY = "append_only"
    IMMUTABLE = "immutable"
    GENERATED = "generated"


@dataclass(frozen=True)
class ModeDependentKind:
    """A region whose effective kind depends on a mode string.

    Example:
        ModeDependentKind(
            default=RegionKind.REPLACEABLE,
            modes={"approved": RegionKind.IMMUTABLE},
        )

    The caller computes the mode from doc state (e.g. plan decisions all approved
    → mode='approved') and passes it to write_region(mode=...). `.resolve(mode)`
    returns the effective RegionKind; flat entries ignore mode.
    """

    default: RegionKind
    modes: dict[str, RegionKind] = field(default_factory=dict)

    def resolve(self, mode: str | None) -> RegionKind:
        if mode is not None and mode in self.modes:
            return self.modes[mode]
        return self.default


RegionEntry = RegionKind | ModeDependentKind


def resolve_kind(entry: RegionEntry, mode: str | None) -> RegionKind:
    """Resolve a RegionEntry to a flat RegionKind under the given mode."""
    if isinstance(entry, ModeDependentKind):
        return entry.resolve(mode)
    return entry


@dataclass(frozen=True)
class RegionRegistry:
    """Per-doc-kind registry declaring named regions and pattern-based regions."""

    doc_kind: str
    regions: dict[str, RegionEntry] = field(default_factory=dict)
    # patterns: {regex_pattern: RegionEntry}. E.g. {r"^round_\d+_findings$": REPLACEABLE}.
    patterns: dict[str, RegionEntry] = field(default_factory=dict)

    def lookup(self, region_name: str) -> RegionEntry | None:
        """Find the registry entry for a region name (literal first, then patterns)."""
        if region_name in self.regions:
            return self.regions[region_name]
        import re as _re

        for pattern, entry in self.patterns.items():
            if _re.match(pattern, region_name):
                return entry
        return None

    def all_region_names(self) -> set[str]:
        """Return all explicitly-named regions (does not enumerate pattern matches)."""
        return set(self.regions.keys())


# ---------------------------------------------------------------------------
# WriteResult — return value of write_region / update_frontmatter_field
# ---------------------------------------------------------------------------


WriteStrategy = Literal[
    "markers",
    "frontmatter_field_update",
    "create_stub",
    "noop",
]


@dataclass(frozen=True)
class WriteResult:
    """Outcome of a write_region or update_frontmatter_field call."""

    path: Path
    region_name: str
    strategy: WriteStrategy
    kind_applied: RegionKind | None
    bytes_changed: int
    warning: str | None = None


# ---------------------------------------------------------------------------
# Hardcoded version loader (AD-1 versioning lite; full dispatch is TASK-0)
# ---------------------------------------------------------------------------


def load_registry(kind: str, version: str) -> RegionRegistry:
    """Load the registry for a (kind, version) pair.

    In v1.0.0 only `research-1.0.0` is populated. Other (kind, version) pairs
    raise UnknownTemplateVersion. Plan/design/audit/bug/procedure registries
    ship in Phase 3.
    """
    key = (kind, version)
    if key not in _REGISTRY_TABLE:
        raise UnknownTemplateVersion(
            f"Unknown template_version: {kind}-{version}. "
            f"Known versions: {sorted(f'{k[0]}-{k[1]}' for k in _REGISTRY_TABLE)}."
        )
    loader = _REGISTRY_TABLE[key]
    return loader()


def _load_research_100() -> RegionRegistry:
    from .registries.research import _1_0_0 as research_1_0_0

    return research_1_0_0.REGISTRY


def _load_research_110() -> RegionRegistry:
    from .registries.research import _1_1_0 as research_1_1_0

    return research_1_1_0.REGISTRY


def _load_research_120() -> RegionRegistry:
    from .registries.research import _1_2_0 as research_1_2_0

    return research_1_2_0.REGISTRY


def _load_plan_100() -> RegionRegistry:
    from .registries.plan import _1_0_0 as plan_1_0_0

    return plan_1_0_0.REGISTRY


def _load_design_100() -> RegionRegistry:
    from .registries.design import _1_0_0 as design_1_0_0

    return design_1_0_0.REGISTRY


def _load_audit_100() -> RegionRegistry:
    from .registries.audit import _1_0_0 as audit_1_0_0

    return audit_1_0_0.REGISTRY


def _load_bug_100() -> RegionRegistry:
    from .registries.bug import _1_0_0 as bug_1_0_0

    return bug_1_0_0.REGISTRY


def _load_procedure_100() -> RegionRegistry:
    from .registries.procedure import _1_0_0 as procedure_1_0_0

    return procedure_1_0_0.REGISTRY


def _load_analysis_100() -> RegionRegistry:
    from .registries.analysis import _1_0_0 as analysis_1_0_0

    return analysis_1_0_0.REGISTRY


def _load_handoff_100() -> RegionRegistry:
    from .registries.handoff import _1_0_0 as handoff_1_0_0

    return handoff_1_0_0.REGISTRY


def _load_tool_100() -> RegionRegistry:
    from .registries.tool import _1_0_0 as tool_1_0_0

    return tool_1_0_0.REGISTRY


def _load_test_100() -> RegionRegistry:
    from .registries.test import _1_0_0 as test_1_0_0

    return test_1_0_0.REGISTRY


def _load_spec_100() -> RegionRegistry:
    from .registries.spec import _1_0_0 as spec_1_0_0

    return spec_1_0_0.REGISTRY


def _load_spec_200() -> RegionRegistry:
    from .registries.spec import _2_0_0 as spec_2_0_0

    return spec_2_0_0.REGISTRY


def _load_docket_100() -> RegionRegistry:
    from .registries.docket import _1_0_0 as docket_1_0_0

    return docket_1_0_0.REGISTRY


def _load_fable_prompt_100() -> RegionRegistry:
    from .registries.fable_prompt import _1_0_0 as fable_prompt_1_0_0

    return fable_prompt_1_0_0.REGISTRY


def _load_goal_100() -> RegionRegistry:
    try:
        from .registries.goal import _1_0_0 as goal_1_0_0
    except ImportError as exc:
        raise UnknownTemplateVersion("goal", "1.0.0") from exc

    return goal_1_0_0.REGISTRY


def _load_loop_contract_100() -> RegionRegistry:
    from .registries.loop_contract import _1_0_0 as loop_contract_1_0_0

    return loop_contract_1_0_0.REGISTRY


# Lazy-loader table — registry modules are imported on demand so Phase 3 can
# populate the empty kinds without circular-import gymnastics.
_REGISTRY_TABLE: dict[tuple[str, str], "callable[[], RegionRegistry]"] = {  # noqa: UP037
    ("research", "1.0.0"): _load_research_100,
    ("research", "1.1.0"): _load_research_110,  # TASK-0: + appendix_provenance
    ("research", "1.2.0"): _load_research_120,  # TASK-0: APA footnote Sources (content-only)
    ("plan", "1.0.0"): _load_plan_100,
    ("design", "1.0.0"): _load_design_100,
    ("audit", "1.0.0"): _load_audit_100,
    ("bug", "1.0.0"): _load_bug_100,
    ("procedure", "1.0.0"): _load_procedure_100,
    # New Doc Kinds extension (TASK-0, D13/D16 — stub-only for v1.0.0):
    ("analysis", "1.0.0"): _load_analysis_100,
    ("handoff", "1.0.0"): _load_handoff_100,
    ("tool", "1.0.0"): _load_tool_100,
    ("test", "1.0.0"): _load_test_100,
    # TASK-0: spec doc kind (deliberation-free; canonical in ai-harness/docs/specs/).
    ("spec", "1.0.0"): _load_spec_100,
    ("spec", "2.0.0"): _load_spec_200,
    # TASK-0: docket doc kind (canonical in ai-harness/docs/docket/).
    ("docket", "1.0.0"): _load_docket_100,
    # TASK-0: fable-prompt doc kind (canonical STUB in ai-harness/docs/prompts/orchestrator/).
    ("fable-prompt", "1.0.0"): _load_fable_prompt_100,
    # TASK-0 T-2.1: loop-contract doc kind (Spec-Kit-isomorphic task contract).
    ("loop-contract", "1.0.0"): _load_loop_contract_100,
}


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


if _module_available("aido.doc_contract.registries.goal._1_0_0"):
    _REGISTRY_TABLE[("goal", "1.0.0")] = _load_goal_100


def known_versions(kind: str) -> list[str]:
    """Return the list of versions registered for a given doc kind."""
    return sorted(v for (k, v) in _REGISTRY_TABLE if k == kind)


def known_kinds() -> list[str]:
    """Return the list of doc kinds with at least one registry."""
    return sorted({k for (k, _v) in _REGISTRY_TABLE})


CURRENT_VERSION = "1.0.0"  # TASK-0 default across kinds.

# Per-kind overrides where a kind has advanced past CURRENT_VERSION.
CURRENT_VERSION_BY_KIND = {
    "research": "1.2.0",  # TASK-0: APA footnote-def Sources convention
    "spec": "2.0.0",
}


def current_version(kind: str) -> str:
    """Latest schema version aido authors for a given doc kind."""
    return CURRENT_VERSION_BY_KIND.get(kind, CURRENT_VERSION)
