"""Devflow's backward-move table and the router bounds that guard every move on it.

``BACKWARD_TARGETS`` mirrors the "Allowed backward targets" column of the stage table in
``docs/designs/unified-autonomous-execution-pipeline.md``; ``tests/test_devflow_transitions.py``
reads that column and fails when the two drift. ``ReworkRouter`` enforces the three
router-side bounds that concern backward moves: the per-stage attempt cap, the global
rework budget and the oscillation detector. Token, wall-clock and cost budgets are run
budgets checked elsewhere.

A stage's attempt count includes its first forward entry, so with the default cap of 3 a
stage can be routed back into twice. Both caps halt as ``halted_budget``; a repeated
``(source, target, normalized reason)`` fingerprint halts as ``halted_stagnation``. A
halt leaves the router's counters unchanged.

``disabled_stages`` names the optional stages (``OPTIONAL_STAGES``: S1 research and S3 design
audit) a run's config turned off. A backward move into or out of a disabled stage is refused
like an undeclared one, and disabling a required stage refuses to build the router.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from aido.devflow_terminals import TerminalOutcome


class Stage(str, Enum):
    INTAKE = "intake"
    RESEARCH = "research"
    PLAN = "plan"
    DESIGN_AUDIT = "design_audit"
    IMPLEMENT = "implement"
    REVIEW = "review"
    MERGE_GATE = "merge_gate"
    CLOSE_OUT = "close_out"


STAGES: tuple[Stage, ...] = tuple(Stage)

BACKWARD_TARGETS: Mapping[Stage, frozenset[Stage]] = MappingProxyType(
    {
        Stage.INTAKE: frozenset(),
        Stage.RESEARCH: frozenset(),
        Stage.PLAN: frozenset({Stage.RESEARCH}),
        Stage.DESIGN_AUDIT: frozenset({Stage.PLAN, Stage.RESEARCH}),
        Stage.IMPLEMENT: frozenset({Stage.PLAN}),
        Stage.REVIEW: frozenset({Stage.IMPLEMENT, Stage.PLAN, Stage.RESEARCH}),
        Stage.MERGE_GATE: frozenset({Stage.IMPLEMENT, Stage.PLAN, Stage.RESEARCH}),
        Stage.CLOSE_OUT: frozenset(),
    }
)

OPTIONAL_STAGES: frozenset[Stage] = frozenset({Stage.RESEARCH, Stage.DESIGN_AUDIT})

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_REWORK_BUDGET = 6


class IllegalTransitionError(ValueError):
    """A stage asked for a backward move the table does not declare."""


@dataclass(frozen=True)
class RouteBack:
    target: Stage


@dataclass(frozen=True)
class Halt:
    outcome: TerminalOutcome
    reason: str


def _fingerprint(source: Stage, target: Stage, reason: str) -> tuple[Stage, Stage, str]:
    return source, target, " ".join(reason.lower().split())


@dataclass
class ReworkRouter:
    max_attempts: Mapping[Stage, int] = field(default_factory=dict)
    rework_budget: int = DEFAULT_REWORK_BUDGET
    attempts: dict[Stage, int] = field(default_factory=dict)
    rework_used: int = 0
    fingerprints: set[tuple[Stage, Stage, str]] = field(default_factory=set)
    disabled_stages: frozenset[Stage] = frozenset()

    def __post_init__(self) -> None:
        required = sorted(stage.value for stage in self.disabled_stages - OPTIONAL_STAGES)
        if required:
            raise ValueError(f"only optional stages may be disabled, not {required}")

    def cap(self, stage: Stage) -> int:
        return self.max_attempts.get(stage, DEFAULT_MAX_ATTEMPTS)

    def entries(self, stage: Stage) -> int:
        return 1 + self.attempts.get(stage, 0)

    def route_back(self, source: Stage, target: Stage | None, reason: str) -> RouteBack | Halt:
        """Take one declared backward move, or halt when a bound would be crossed."""
        if target is None and source is Stage.MERGE_GATE:
            return Halt(TerminalOutcome.NEEDS_HUMAN, "merge gate rejected with no routable target")
        if target not in BACKWARD_TARGETS[source]:
            allowed = sorted(t.value for t in BACKWARD_TARGETS[source])
            raise IllegalTransitionError(
                f"{source.value} may route back only to {allowed}, not {target!r}"
            )
        disabled = sorted(s.value for s in {source, target} & self.disabled_stages)
        if disabled:
            raise IllegalTransitionError(
                f"{source.value} may not route back to {target.value}: {disabled} disabled"
            )
        fingerprint = _fingerprint(source, target, reason)
        if fingerprint in self.fingerprints:
            return Halt(TerminalOutcome.HALTED_STAGNATION, f"repeated rework {fingerprint}")
        if self.rework_used >= self.rework_budget:
            return Halt(TerminalOutcome.HALTED_BUDGET, f"rework budget {self.rework_budget} spent")
        if self.entries(target) >= self.cap(target):
            return Halt(
                TerminalOutcome.HALTED_BUDGET,
                f"{target.value} reached its attempt cap {self.cap(target)}",
            )
        self.fingerprints.add(fingerprint)
        self.rework_used += 1
        self.attempts[target] = self.attempts.get(target, 0) + 1
        return RouteBack(target)
