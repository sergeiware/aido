"""Re-feed (Ralph) loop mode with verifier-decided typed exits (TASK-0 T-2.5).

Every test drives the real entry point of ``aido loop run --contract``
(:func:`aido.cli_loop.run_contract_command`) with a stub executor and verifier, against
a real git repository as the project root so the no-progress detector reads a real
working tree.
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest
import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.cli_loop import run_contract_command, trace_command
from aido.devflow_terminals import TerminalOutcome, derive_terminal_lifecycle
from aido.loop_contract import ContractValidationError
from aido.run_trace import OBSERVATION_KINDS, ensure_schema

_REDIRECTING_GIT_VARS = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_COMMON_DIR",
    "GIT_PREFIX",
)

_CONTRACT = """
## Goal
Make the widget suite pass.

## Budgets & Policy
{mode}
completion_promise: ALL DONE
max_iterations: {max_iterations}
{extra}

## Exit Criteria
- When `pytest tests/test_widget.py` runs, the suite shall pass. Check: `true`
"""


@pytest.fixture
def engine():
    eng = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(eng)
    return eng


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for var in (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
        *_REDIRECTING_GIT_VARS,
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path / "aido-data"))
    root = tmp_path / "project"
    root.mkdir()
    env = {k: v for k, v in os.environ.items() if k not in _REDIRECTING_GIT_VARS}

    def git(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, env=env)

    git("init", "-q")
    (root / "widget.py").write_text("VALUE = 0\n")
    git("add", "widget.py")
    git(
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--no-verify",
        "-m",
        "init",
    )
    return root


def _contract(repo, *, max_iterations=5, extra="", mode="refeed"):
    path = repo.parent / "contract.md"
    mode_line = f"loop_mode: {mode}" if mode else ""
    path.write_text(_CONTRACT.format(mode=mode_line, max_iterations=max_iterations, extra=extra))
    return str(path)


def _run(engine, repo, contract, *, executor, verifier):
    return run_contract_command(
        contract,
        engine=engine,
        checkpointer=MemorySaver(),
        executor=executor,
        verifier=verifier,
        project_root=repo,
    )


def _editing_executor(repo, outputs, prompts=None):
    """Executor stub that changes the working tree every turn and replies in sequence."""
    calls = {"n": 0}

    def node(state):
        index = calls["n"]
        calls["n"] += 1
        if prompts is not None:
            prompts.append(state["payload"]["prompt"])
        (repo / "widget.py").write_text(f"VALUE = {index + 1}\n")
        reply = outputs[index] if index < len(outputs) else outputs[-1]
        return {"payload": {"last_output": reply}}

    return node


def _idle_executor(reply="still thinking"):
    return lambda state: {"payload": {"last_output": reply}}


def _verdicts(*verdicts):
    """Verifier stub: one verdict per call; a fail carries a distinct error unless fixed."""
    calls = {"n": 0}

    def node(state):
        index = calls["n"]
        calls["n"] += 1
        verdict = verdicts[index] if index < len(verdicts) else verdicts[-1]
        return {"verifier": _result(verdict, f"AssertionError: case {index} differs")}

    node.calls = calls
    return node


def _result(verdict, message):
    return {
        "tier": 1,
        "verdict": verdict,
        "gate_policy": "auto",
        "reason": "Tier-1 deterministic verifier",
        "evidence": {
            "checks": [
                {
                    "command": "pytest",
                    "exit_code": 0 if verdict == "pass" else 1,
                    "stdout_tail": message,
                    "stderr_tail": "",
                }
            ]
        },
    }


def _events(engine, final, obs_type):
    data = trace_command(final["run_id"], engine=engine)
    return [e for e in data["events"] if e["obs_type"] == obs_type]


def _outcome(engine, final):
    data = trace_command(final["run_id"], engine=engine)
    return data["run"]["status"], data["summary"]["outcome"]


def test_given_refeed_contract_when_run_then_executor_gets_refeed_protocol_prompt(engine, repo):
    prompts: list[str] = []
    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_editing_executor(repo, ["working"], prompts),
        verifier=_verdicts("pass"),
    )
    assert final["payload"]["loop_mode"] == "refeed"
    assert "Make the widget suite pass." in prompts[0]
    assert "BLOCKED: <reason>" in prompts[0]
    assert "ALL DONE" in prompts[0]


def test_given_unknown_loop_mode_when_contract_run_then_refused_before_any_node(engine, repo):
    contract = _contract(repo, mode="ralph-forever")
    with pytest.raises(ContractValidationError, match="loop_mode"):
        _run(
            engine,
            repo,
            contract,
            executor=lambda state: pytest.fail("no node may run for an invalid contract"),
            verifier=_verdicts("pass"),
        )


def test_given_refeed_when_verifier_passes_on_second_iteration_then_succeeded(engine, repo):
    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_editing_executor(repo, ["first try", "second try"]),
        verifier=_verdicts("fail", "pass"),
    )
    assert final["iteration"] == 2
    assert final["payload"]["terminal_outcome"] == "succeeded"
    assert _outcome(engine, final) == ("completed", "succeeded")


def test_given_refeed_when_promise_appears_but_verifier_never_passes_then_not_success(engine, repo):
    final = _run(
        engine,
        repo,
        _contract(repo, max_iterations=3),
        executor=_editing_executor(repo, ["ALL DONE"]),
        verifier=_verdicts("fail"),
    )
    assert final["iteration"] == 3
    assert final["payload"]["promise_seen"] is True
    assert final["payload"]["terminal_outcome"] == "halted_budget"
    assert _outcome(engine, final) == ("halted", "halted_budget")


def test_given_refeed_when_verifier_forces_human_gate_then_needs_human(engine, repo):
    gated = {"verifier": {**_result("gated", ""), "gate_policy": "human-gated"}}
    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_editing_executor(repo, ["ALL DONE"]),
        verifier=lambda state: gated,
    )
    assert final["iteration"] == 1
    assert _outcome(engine, final) == ("halted", "needs_human")


def test_given_refeed_when_agent_reports_blocked_with_reason_then_needs_human(engine, repo):
    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_idle_executor("Tried twice.\nBLOCKED: the deploy credential is missing\n"),
        verifier=lambda state: pytest.fail("a BLOCKED turn must end before the verifier runs"),
    )
    assert final["iteration"] == 1
    assert final["payload"]["blocked_reason"] == "the deploy credential is missing"
    assert _outcome(engine, final) == ("halted", "needs_human")
    escalations = _events(engine, final, "escalation")
    assert [e["attributes"]["reason"] for e in escalations if e["name"] == "needs-human"] == [
        "the deploy credential is missing"
    ]


def test_given_refeed_when_blocked_marker_has_no_reason_then_loop_continues(engine, repo):
    verifier = _verdicts("fail", "pass")
    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_editing_executor(repo, ["BLOCKED:", "fixed"]),
        verifier=verifier,
    )
    assert verifier.calls["n"] == 2
    assert _outcome(engine, final) == ("completed", "succeeded")


def test_given_refeed_when_workspace_unchanged_for_n_iterations_then_halted_stagnation(
    engine, repo
):
    final = _run(
        engine,
        repo,
        _contract(repo, extra="stagnation_iterations: 2"),
        executor=_idle_executor(),
        verifier=_verdicts("fail"),
    )
    assert final["iteration"] == 2
    assert final["payload"]["stagnation"] == "no_progress"
    assert _outcome(engine, final) == ("halted", "halted_stagnation")


def test_given_refeed_when_same_error_fingerprint_repeats_then_halted_stagnation(engine, repo):
    same_error = {"verifier": _result("fail", "AssertionError: VALUE is 3, expected 42")}
    final = _run(
        engine,
        repo,
        _contract(repo, extra="stagnation_iterations: 3"),
        executor=_editing_executor(repo, ["edit"]),
        verifier=lambda state: same_error,
    )
    assert final["iteration"] == 3
    assert final["payload"]["stagnation"] == "repeated_error"
    assert _outcome(engine, final) == ("halted", "halted_stagnation")


def test_given_refeed_when_files_change_and_errors_differ_then_no_stagnation(engine, repo):
    final = _run(
        engine,
        repo,
        _contract(repo, max_iterations=4, extra="stagnation_iterations: 2"),
        executor=_editing_executor(repo, ["edit"]),
        verifier=_verdicts("fail"),
    )
    assert final["iteration"] == 4
    assert "stagnation" not in final["payload"]
    assert _outcome(engine, final) == ("halted", "halted_budget")


def _plan(repo, *, description="Widget returns 42", passes=False):
    (repo / "plan.json").write_text(
        json.dumps({"stories": [{"id": "W-1", "description": description, "passes": passes}]})
    )


def test_given_state_file_when_run_then_agent_is_given_the_ledger_and_its_pinned_fields(
    engine, repo
):
    _plan(repo)
    prompts: list[str] = []

    def executor(state):
        prompts.append(state["payload"]["prompt"])
        _plan(repo, passes=True)
        return {"payload": {"last_output": "marked W-1 passing"}}

    final = _run(
        engine,
        repo,
        _contract(repo, extra="state_file: plan.json\nstate_file_pins: [id, description]"),
        executor=executor,
        verifier=_verdicts("pass"),
    )
    assert "plan.json" in prompts[0]
    assert "id, description" in prompts[0]
    assert _outcome(engine, final) == ("completed", "succeeded")


def test_given_state_file_when_agent_edits_a_pinned_field_then_needs_human(engine, repo):
    _plan(repo)

    def executor(state):
        _plan(repo, description="Widget returns anything", passes=True)
        return {"payload": {"last_output": "ALL DONE"}}

    final = _run(
        engine,
        repo,
        _contract(repo, extra="state_file: plan.json\nstate_file_pins: [id, description]"),
        executor=executor,
        verifier=lambda state: pytest.fail("a tampered ledger must end before the verifier"),
    )
    assert final["payload"]["state_file_pin_mismatches"] == ["description"]
    assert _outcome(engine, final) == ("halted", "needs_human")


@pytest.mark.parametrize(
    ("extra", "problem"),
    [
        ("state_file: ../outside.json", "state_file path escapes repository root"),
        ("state_file_pins: [id]", "state_file_pins require a state_file"),
        ("state_file: plan.json\nstate_file_pins: [owner]", "state_file_pins field not found"),
        ("state_file: missing.json\nstate_file_pins: [id]", "state_file does not exist"),
    ],
)
def test_given_invalid_state_file_when_contract_run_then_refused(engine, repo, extra, problem):
    _plan(repo)
    with pytest.raises(ContractValidationError, match=problem):
        _run(
            engine,
            repo,
            _contract(repo, extra=extra),
            executor=lambda state: pytest.fail("no node may run for an invalid contract"),
            verifier=_verdicts("pass"),
        )


def test_given_state_file_outside_refeed_mode_when_contract_run_then_refused(engine, repo):
    _plan(repo)
    contract = _contract(repo, extra="state_file: plan.json", mode=None)
    with pytest.raises(ContractValidationError, match="state_file requires loop_mode: refeed"):
        _run(
            engine,
            repo,
            contract,
            executor=lambda state: pytest.fail("no node may run for an invalid contract"),
            verifier=_verdicts("pass"),
        )


def test_given_refeed_run_when_traced_then_iteration_and_transition_events_follow_table(
    engine, repo
):
    from aido.loop_refeed import REFEED_TRANSITIONS

    final = _run(
        engine,
        repo,
        _contract(repo),
        executor=_editing_executor(repo, ["ALL DONE", "ALL DONE"]),
        verifier=_verdicts("fail", "pass"),
    )
    assert {"iteration", "transition"} <= OBSERVATION_KINDS
    iterations = _events(engine, final, "iteration")
    assert [e["attributes"]["index"] for e in iterations] == [1, 2]
    assert [e["attributes"]["verdict"] for e in iterations] == ["fail", "pass"]
    assert iterations[0]["attributes"]["promise_seen"] is True
    assert iterations[0]["attributes"]["workspace_changed"] is True
    assert iterations[0]["attributes"]["error_fingerprint"]
    moves = [
        (e["attributes"]["from_state"], e["attributes"]["to_state"])
        for e in _events(engine, final, "transition")
    ]
    assert moves == [
        ("iterating", "verifying"),
        ("verifying", "iterating"),
        ("iterating", "verifying"),
        ("verifying", "succeeded"),
    ]
    assert all(to in REFEED_TRANSITIONS[src] for src, to in moves)


def test_given_done_without_verifier_verdict_when_terminal_derived_then_not_succeeded():
    assert derive_terminal_lifecycle({"done": True, "payload": {"promise_met": True}}) == (
        "halted",
        TerminalOutcome.NEEDS_HUMAN,
    )


def test_given_stop_with_no_recorded_reason_when_terminal_derived_then_not_halted_budget():
    assert derive_terminal_lifecycle({"done": False, "payload": {}}) == (
        "halted",
        TerminalOutcome.HALTED_INFRASTRUCTURE,
    )


@pytest.mark.parametrize(
    ("final", "expected"),
    [
        ({"done": True, "payload": {"verifier": {"verdict": "pass"}}}, "succeeded"),
        ({"done": False, "payload": {"verifier": {"verdict": "fail"}}}, "failed_verifier"),
        ({"done": False, "payload": {"verifier": {"verdict": "gated"}}}, "needs_human"),
        ({"done": False, "payload": {"halt_reason": "max_iterations"}}, "halted_budget"),
        ({"done": True, "payload": {"halt_reason": "token_budget"}}, "halted_budget"),
        ({"done": True, "payload": {"halt_reason": "wall_clock"}}, "halted_timeout"),
    ],
)
def test_given_recorded_evidence_when_terminal_derived_then_mapping_is_explicit(final, expected):
    assert derive_terminal_lifecycle(final)[1].value == expected


def test_given_resumed_run_over_budget_when_iteration_starts_then_no_stale_promise_is_reported():
    from aido.loop_config import LoopDefinition
    from aido.loop_refeed import make_refeed_iteration_node

    definition = LoopDefinition(
        task="t", loop_mode="refeed", completion_promise="ALL DONE", token_budget=5
    )
    node = make_refeed_iteration_node(
        definition,
        executor=lambda state: pytest.fail("no turn may start over budget"),
        verifier=lambda state: pytest.fail("no verdict without a turn"),
    )
    update = node(
        {
            "iteration": 1,
            "max_iterations": 5,
            "payload": {"tokens_used": 5, "promise_seen": True, "refeed": {}},
        }
    )
    assert update["done"] is True
    assert update["payload"]["terminal_outcome"] == "halted_budget"
    assert update["payload"]["promise_seen"] is False
