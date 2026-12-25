"""Devflow's backward moves come from one table, and the router bounds hold on any sequence.

The table is ``BACKWARD_TARGETS``; the design doc's stage table is its source, and the
first test fails when the two drift. The move tests are generated from the table, and the
Hypothesis machine drives random outcome sequences through the router to check the
router-enforced bounds (per-stage attempt cap, global rework budget, oscillation).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from aido.devflow_terminals import TerminalOutcome
from aido.devflow_transitions import (
    BACKWARD_TARGETS,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_REWORK_BUDGET,
    OPTIONAL_STAGES,
    STAGES,
    Halt,
    IllegalTransitionError,
    ReworkRouter,
    RouteBack,
    Stage,
)

DESIGN = (
    Path(__file__).resolve().parents[1] / "docs/designs/unified-autonomous-execution-pipeline.md"
)
LEGAL = sorted((s, t) for s, targets in BACKWARD_TARGETS.items() for t in targets)
ILLEGAL = sorted((s, t) for s in STAGES for t in STAGES if t not in BACKWARD_TARGETS[s])
REASONS = ("tests fail", "Tests  FAIL", "missing AC evidence", "design gap")


def _design_backward_targets() -> dict[Stage, frozenset[Stage]]:
    text = DESIGN.read_text(encoding="utf-8")
    section = text.split("### Stages, with the TASK-0 absorptions named", 1)[1]
    table: dict[Stage, frozenset[Stage]] = {}
    for line in section.splitlines():
        row = re.match(r"\|\s*S(\d)\b", line)
        if row:
            column = line.strip().strip("|").split("|")[-1]
            targets = re.findall(r"\bS(\d)\b", column)
            table[STAGES[int(row.group(1))]] = frozenset(STAGES[int(n)] for n in targets)
        elif table and not line.startswith("|"):
            break
    return table


def test_given_the_design_stage_table_when_read_then_it_equals_the_backward_table():
    if not DESIGN.is_file():
        pytest.skip("internal design doc is not included in the public distribution")
    assert _design_backward_targets() == dict(BACKWARD_TARGETS)


@pytest.mark.parametrize(("source", "target"), LEGAL)
def test_given_a_declared_backward_move_when_routed_then_the_router_takes_it(source, target):
    assert ReworkRouter().route_back(source, target, "tests fail") == RouteBack(target)


@pytest.mark.parametrize(("source", "target"), ILLEGAL)
def test_given_an_undeclared_move_when_routed_then_the_router_refuses_it(source, target):
    router = ReworkRouter()

    with pytest.raises(IllegalTransitionError):
        router.route_back(source, target, "tests fail")
    assert router.rework_used == 0


INTO_OPTIONAL = sorted((s, t) for s, t in LEGAL if t in OPTIONAL_STAGES)
OUT_OF_OPTIONAL = sorted((s, t) for s, t in LEGAL if s in OPTIONAL_STAGES)


def test_given_the_design_flow_when_read_then_its_optional_stages_equal_the_router_set():
    if not DESIGN.is_file():
        pytest.skip("internal design doc is not included in the public distribution")
    marked = re.findall(r"S(\d)\[S\d [^\]]*optional\]", DESIGN.read_text(encoding="utf-8"))

    assert frozenset(STAGES[int(n)] for n in marked) == OPTIONAL_STAGES


@pytest.mark.parametrize(("source", "target"), INTO_OPTIONAL)
def test_given_a_disabled_optional_stage_when_routed_back_into_then_the_router_refuses_it(
    source, target
):
    router = ReworkRouter(disabled_stages=frozenset({target}))

    with pytest.raises(IllegalTransitionError, match="disabled"):
        router.route_back(source, target, "tests fail")
    assert router.rework_used == 0
    assert router.attempts == {}


@pytest.mark.parametrize(("source", "target"), OUT_OF_OPTIONAL)
def test_given_a_disabled_optional_stage_when_it_routes_back_then_the_router_refuses_it(
    source, target
):
    router = ReworkRouter(disabled_stages=frozenset({source}))

    with pytest.raises(IllegalTransitionError, match="disabled"):
        router.route_back(source, target, "tests fail")
    assert router.rework_used == 0


@pytest.mark.parametrize("stage", sorted(OPTIONAL_STAGES))
def test_given_one_optional_stage_disabled_when_others_route_then_their_moves_still_land(stage):
    open_moves = [(s, t) for s, t in LEGAL if stage not in (s, t)]

    assert open_moves
    for source, target in open_moves:
        assert ReworkRouter(disabled_stages=frozenset({stage})).route_back(
            source, target, "tests fail"
        ) == RouteBack(target)


@pytest.mark.parametrize("stage", sorted(set(STAGES) - {Stage.RESEARCH, Stage.DESIGN_AUDIT}))
def test_given_a_required_stage_when_disabled_then_the_router_refuses_to_start(stage):
    with pytest.raises(ValueError, match="optional"):
        ReworkRouter(disabled_stages=frozenset({stage}))


def test_given_a_merge_gate_rejection_without_a_target_when_routed_then_it_needs_a_human():
    halt = ReworkRouter().route_back(Stage.MERGE_GATE, None, "rejected")

    assert isinstance(halt, Halt)
    assert halt.outcome is TerminalOutcome.NEEDS_HUMAN


def test_given_a_stage_outcome_without_a_target_when_routed_then_the_router_refuses_it():
    with pytest.raises(IllegalTransitionError):
        ReworkRouter().route_back(Stage.REVIEW, None, "tests fail")


def test_given_no_configured_bounds_when_a_router_starts_then_it_uses_the_design_defaults():
    router = ReworkRouter()

    assert (DEFAULT_MAX_ATTEMPTS, DEFAULT_REWORK_BUDGET) == (3, 6)
    assert router.rework_budget == DEFAULT_REWORK_BUDGET
    assert all(router.cap(stage) == DEFAULT_MAX_ATTEMPTS for stage in STAGES)


class RouterBounds(RuleBasedStateMachine):
    """Random outcome sequences never break a router-enforced bound."""

    @initialize(
        budget=st.integers(min_value=1, max_value=8),
        caps=st.dictionaries(st.sampled_from(STAGES), st.integers(min_value=1, max_value=4)),
    )
    def start(self, budget, caps):
        self.router = ReworkRouter(max_attempts=caps, rework_budget=budget)
        self.accepted: set[tuple[Stage, Stage, str]] = set()
        self.entries = dict.fromkeys(STAGES, 1)
        self.rework = 0

    @rule(
        source=st.sampled_from(STAGES),
        destination=st.none() | st.sampled_from(STAGES),
        reason=st.sampled_from(REASONS),
    )
    def route(self, source, destination, reason):
        target = destination
        before = (self.router.rework_used, dict(self.router.attempts))
        legal = target in BACKWARD_TARGETS[source]
        if not legal and not (source is Stage.MERGE_GATE and target is None):
            with pytest.raises(IllegalTransitionError):
                self.router.route_back(source, target, reason)
            assert (self.router.rework_used, dict(self.router.attempts)) == before
            return

        result = self.router.route_back(source, target, reason)
        fingerprint = (source, target, " ".join(reason.lower().split()))
        capped = target is not None and self.entries[target] >= self.router.cap(target)
        if target is None:
            expected = TerminalOutcome.NEEDS_HUMAN
        elif fingerprint in self.accepted:
            expected = TerminalOutcome.HALTED_STAGNATION
        elif self.rework >= self.router.rework_budget or capped:
            expected = TerminalOutcome.HALTED_BUDGET
        else:
            expected = None

        if expected is None:
            assert result == RouteBack(target)
            self.accepted.add(fingerprint)
            self.entries[target] += 1
            self.rework += 1
        else:
            assert isinstance(result, Halt)
            assert result.outcome is expected
            assert (self.router.rework_used, dict(self.router.attempts)) == before

    @invariant()
    def rework_stays_within_the_budget(self):
        assert self.router.rework_used == self.rework <= self.router.rework_budget

    @invariant()
    def no_stage_runs_past_its_attempt_cap(self):
        for stage in STAGES:
            assert self.router.entries(stage) == self.entries[stage] <= self.router.cap(stage)


RouterBounds.TestCase.settings = settings(max_examples=200, stateful_step_count=40)
test_given_random_outcome_sequences_when_routed_then_every_bound_holds = RouterBounds.TestCase
