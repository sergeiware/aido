"""Closed, typed routing for audit-loop exit valves."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from aido.devflow_terminals import TerminalOutcome


class PauseReason(str, Enum):
    CHECK_UNRUNNABLE = "check_unrunnable"
    DECISION_NEEDED = "decision_needed"
    CAP_WAIVER_REQUESTED = "cap_waiver_requested"
    MAJOR_UNJUSTIFIED = "major_unjustified"


@dataclass(frozen=True)
class ValveConditions:
    """The eight named condition domains in AC-DT-valve-routing."""

    evidence_broken: bool = False
    scope_breach: bool = False
    check_unrunnable: bool = False
    decision_needed: bool = False
    cap_with_progress: bool = False
    major_unjustified: bool = False
    cap_without_progress: bool = False
    unclassified: bool = False

    def __post_init__(self) -> None:
        if not all(isinstance(value, bool) for value in vars(self).values()):
            raise TypeError("exit-valve conditions must be booleans")


@dataclass(frozen=True)
class ValveRoute:
    """A halt, pause, or continuation selected by the closed valve table."""

    terminal: TerminalOutcome | None = None
    pause_reason: PauseReason | None = None

    @property
    def paused(self) -> bool:
        return self.pause_reason is not None

    @property
    def halted(self) -> bool:
        return self.terminal is not None


def route_exit_valve(
    conditions: ValveConditions,
    *,
    cap_terminal: TerminalOutcome = TerminalOutcome.HALTED_BUDGET,
) -> ValveRoute:
    """Apply V1, V2, V7, V3, V4, V5, V6, V8, V9; first true wins."""
    if not isinstance(conditions, ValveConditions):
        raise TypeError("conditions must be ValveConditions")
    if conditions.evidence_broken:  # V1
        return ValveRoute(terminal=TerminalOutcome.HALTED_INFRASTRUCTURE)
    if conditions.scope_breach:  # V2
        return ValveRoute(terminal=TerminalOutcome.HALTED_SCOPE)
    if conditions.cap_without_progress:  # V7
        return ValveRoute(terminal=cap_terminal)
    if conditions.check_unrunnable:  # V3
        return ValveRoute(pause_reason=PauseReason.CHECK_UNRUNNABLE)
    if conditions.decision_needed:  # V4
        return ValveRoute(pause_reason=PauseReason.DECISION_NEEDED)
    if conditions.cap_with_progress:  # V5
        return ValveRoute(pause_reason=PauseReason.CAP_WAIVER_REQUESTED)
    if conditions.major_unjustified:  # V6
        return ValveRoute(pause_reason=PauseReason.MAJOR_UNJUSTIFIED)
    if conditions.unclassified:  # V8
        return ValveRoute(terminal=TerminalOutcome.NEEDS_HUMAN_DECISION)
    return ValveRoute()  # V9


def expiry_terminal(reason: PauseReason) -> TerminalOutcome:
    """Return the ratified terminal recorded when a pause is not answered in time."""
    if reason is PauseReason.CAP_WAIVER_REQUESTED:
        return TerminalOutcome.HALTED_BUDGET
    return TerminalOutcome.NEEDS_HUMAN_DECISION
