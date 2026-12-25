"""Phase-C regression coverage for the closed audit exit-valve table."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver

from aido.audit_findings import Disposition, Severity
from aido.audit_round_node import AuditorResult, CheckerResult, FixerResult, make_audit_round_node
from aido.checkpoint_request import CheckpointResult, LeaseProof
from aido.exit_valves import PauseReason, ValveConditions, expiry_terminal, route_exit_valve
from aido.loop_graph import resume_loop, run_loop

sys.path.insert(0, str(Path(__file__).parent))
from test_audit_round_node import (
    _auditor_attestation,
    _check,
    _contract,
    _finding,
    _git,
    _usage,
)


@pytest.mark.parametrize(
    ("conditions", "terminal", "reason"),
    [
        (ValveConditions(evidence_broken=True), "halted_infrastructure", None),  # V1
        (ValveConditions(scope_breach=True), "halted_scope", None),  # V2
        (ValveConditions(cap_without_progress=True), "halted_budget", None),  # V7
        (ValveConditions(check_unrunnable=True), None, PauseReason.CHECK_UNRUNNABLE),  # V3
        (ValveConditions(decision_needed=True), None, PauseReason.DECISION_NEEDED),  # V4
        (ValveConditions(cap_with_progress=True), None, PauseReason.CAP_WAIVER_REQUESTED),  # V5
        (ValveConditions(major_unjustified=True), None, PauseReason.MAJOR_UNJUSTIFIED),  # V6
        (ValveConditions(unclassified=True), "needs_human_decision", None),  # V8
        (ValveConditions(), None, None),  # V9
    ],
)
def test_valves_follow_corrected_evaluation_order(conditions, terminal, reason) -> None:
    route = route_exit_valve(conditions)
    assert (route.terminal.value if route.terminal else None) == terminal
    assert route.pause_reason is reason


@pytest.mark.parametrize(
    "halt",
    ["evidence_broken", "scope_breach", "cap_without_progress"],
)
@pytest.mark.parametrize(
    "pause",
    ["check_unrunnable", "decision_needed", "cap_with_progress", "major_unjustified"],
)
def test_every_halt_pause_pair_halts(halt: str, pause: str) -> None:
    route = route_exit_valve(ValveConditions(**{halt: True, pause: True}))
    assert route.halted
    assert not route.paused


def test_expired_pause_records_ratified_terminal_without_dispatch(tmp_path) -> None:
    repo, contract = _contract(tmp_path)
    released: list[bool] = []
    lease = LeaseProof("lease", 1, 1.0)
    lease.bind_release(lambda: released.append(True))

    def fixer(_: str) -> FixerResult:
        pytest.fail("expired paused round must not dispatch")

    def checker() -> CheckerResult:
        pytest.fail("expired paused round must not dispatch")

    def auditor(_: int, __: tuple) -> AuditorResult:
        pytest.fail("expired paused round must not dispatch")

    def checkpoint(_: object) -> CheckpointResult:
        pytest.fail("expired paused round must not checkpoint")

    def changed() -> tuple[dict[str, tuple[int, int]], int]:
        return {"target.md": (0, 0)}, 0

    def oracle_ok() -> dict[str, str]:
        return {}

    node = make_audit_round_node(
        contract,
        base_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash="e" * 64,
        worktree=repo,
        lease=lease,
        fixer=fixer,
        checker=checker,
        auditor=auditor,
        checkpoint=checkpoint,
        changed=changed,
        oracle_ok=oracle_ok,
        clock=lambda: 10.0,
    )
    out = node(
        {
            "run_id": "r",
            "payload": {
                "cursor": "PAUSED",
                "pause_reason": PauseReason.DECISION_NEEDED.value,
                "pause_expires_at": 9.0,
            },
        }
    )
    assert out["done"] is True
    assert out["payload"]["terminal_outcome"] == expiry_terminal(PauseReason.DECISION_NEEDED).value
    assert released == []


def test_v5_pause_import_resume_converges_without_repeating_round(tmp_path) -> None:
    repo, contract = _contract(tmp_path)
    released: list[bool] = []
    stopped: list[bool] = []
    lease = LeaseProof("lease", 1, 1.0)
    lease.bind_release(lambda: released.append(True))
    changed_calls = 0

    def fixer(_: str) -> FixerResult:
        return FixerResult(True, _usage(), None)

    def checker() -> CheckerResult:
        return CheckerResult((_check(),), ())

    def auditor(number: int, _: tuple) -> AuditorResult:
        if number == 1:
            return AuditorResult(
                (_finding("new", severity=Severity.MINOR, disposition=Disposition.OPEN),),
                _auditor_attestation(),
                _usage(),
            )
        return AuditorResult((), _auditor_attestation(), _usage())

    def checkpoint(request) -> CheckpointResult:
        _git(repo, "commit", "--no-verify", "-qm", "checkpoint")
        from aido.checkpoint_request import request_digest

        return CheckpointResult(_git(repo, "rev-parse", "HEAD"), request_digest(request))

    def changed() -> tuple[dict[str, tuple[int, int]], int]:
        nonlocal changed_calls
        changed_calls += 1
        # First round reaches a diff cap after its audit; the next round is within it.
        if changed_calls <= 2:
            return {"target.md": (401, 0)}, 8
        (repo / "target.md").write_text("resolved\n", encoding="utf-8")
        return {"target.md": (1, 0)}, 2

    def oracle_ok() -> dict[str, str]:
        return {}

    node = make_audit_round_node(
        contract,
        base_sha=_git(repo, "rev-parse", "HEAD"),
        contract_hash="e" * 64,
        worktree=repo,
        lease=lease,
        fixer=fixer,
        checker=checker,
        auditor=auditor,
        checkpoint=checkpoint,
        changed=changed,
        oracle_ok=oracle_ok,
        stop_children=lambda: stopped.append(True),
    )
    checkpointer = MemorySaver()
    paused = run_loop(node, run_id="v5", max_iterations=4, checkpointer=checkpointer)
    assert paused["iteration"] == 1
    assert paused["payload"]["cursor"] == "PAUSED"
    assert paused["payload"]["pause_reason"] == PauseReason.CAP_WAIVER_REQUESTED.value
    assert paused["payload"]["rounds"][-1].round == 1
    assert released == [True] and stopped == [True]

    from aido.cli_loop import import_human_disposition_command
    from aido.loop_graph import build_loop_graph

    app = build_loop_graph(node, checkpointer=checkpointer)
    snapshot = app.get_state({"configurable": {"thread_id": "v5"}})
    sha = snapshot.config["configurable"]["checkpoint_id"]
    import_human_disposition_command(
        "v5",
        disposition={"raised_cap": "max_changed_lines"},
        checkpoint_sha=sha,
        node_fn=node,
        checkpointer=checkpointer,
    )
    imported = app.get_state({"configurable": {"thread_id": "v5"}})
    assert imported.values["payload"]["human_disposition"] == {"raised_cap": "max_changed_lines"}
    final = resume_loop(node, run_id="v5", checkpointer=checkpointer)
    assert final["done"] is True, final
    assert [record.round for record in final["payload"]["rounds"]] == [1, 2]
