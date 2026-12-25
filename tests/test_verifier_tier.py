"""Tests for verifier-tier autonomy binding (TASK-0 T-2.2, D-4).

- Tier-1 deterministic verifier → autonomous progression permitted.
- LLM-judge / agent-tests only → forced human-gated regardless of requested policy.
- Cross-family judge preferred.
- Every check records a verifier + autonomy_decision observation.
- Tier-1 oracle-pin mismatch → fail + evidence + route to human gate.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from aido.backends.turn import TurnResponse
from aido.families import MODEL_FAMILY_REGISTRY, Family, UnknownModelFamilyError, resolve_family
from aido.loop_config import LoopDefinition
from aido.nodes.verifier import (
    check_oracle_pins,
    decide_autonomy,
    hash_file,
    make_verifier_node,
    prefer_cross_family_judge,
    run_deterministic_verifier,
)
from aido.run_trace import RunTrace, ensure_schema, new_run_id


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return RunTrace(engine)


# --- autonomy binding (pure) ----------------------------------------------


def test_deterministic_permits_requested_autonomy():
    policy, _ = decide_autonomy("deterministic", "auto")
    assert policy == "auto"


def test_llm_judge_forces_human_gate():
    policy, reason = decide_autonomy("llm_judge", "auto")
    assert policy == "human-gated"
    assert "weak oracle" in reason


def test_agent_tests_forces_human_gate():
    policy, _ = decide_autonomy("agent_tests", "auto")
    assert policy == "human-gated"


def test_none_forces_human_gate():
    policy, _ = decide_autonomy("none", "auto")
    assert policy == "human-gated"


# --- cross-family judge preference ----------------------------------------


def test_prefers_cross_family_judge():
    chosen = prefer_cross_family_judge(["claude-opus-4-8", "gemini-3.1-pro"], Family.CLAUDE)
    assert chosen == "gemini-3.1-pro"


def test_falls_back_to_same_family_when_no_cross_family():
    chosen = prefer_cross_family_judge(["claude-opus-4-8", "sonnet"], Family.CLAUDE)
    assert chosen == "claude-opus-4-8"


def test_no_judge_configured_returns_none():
    assert prefer_cross_family_judge([], Family.CLAUDE) is None


@pytest.mark.parametrize(("alias", "family"), MODEL_FAMILY_REGISTRY.items())
def test_cross_family_judge_uses_authoritative_registry(alias, family):
    other_family = next(candidate for candidate in Family if candidate is not family)
    assert resolve_family(alias) is family
    assert prefer_cross_family_judge([alias], other_family) == alias


def test_cross_family_judge_rejects_unknown_alias():
    with pytest.raises(UnknownModelFamilyError, match="not-a-model"):
        prefer_cross_family_judge(["not-a-model"], Family.CLAUDE)


# --- deterministic verifier + trace ---------------------------------------


def test_tier1_pass_records_verifier_and_autonomy(monkeypatch):
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    definition = LoopDefinition(
        task="x", verifier_kind="deterministic", verifier_command="true", gate_policy="auto"
    )
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "verifier-test")
    node = make_verifier_node(definition, trace=trace, command_runner=lambda cmd: (0, "ok", ""))
    update = node({"run_id": run_id})

    assert update["verifier"]["verdict"] == "pass"
    assert update["verifier"]["gate_policy"] == "auto"
    kinds = [e.obs_type for e in trace.get_events(run_id)]
    assert "verifier" in kinds and "autonomy_decision" in kinds


def test_tier1_fail_on_nonzero_exit():
    definition = LoopDefinition(
        task="x", verifier_kind="deterministic", verifier_command="false", gate_policy="auto"
    )
    node = make_verifier_node(definition, command_runner=lambda cmd: (1, "", "boom"))
    update = node({"run_id": "r"})
    assert update["verifier"]["verdict"] == "fail"


def test_tier1_runs_and_enforces_every_contract_binding():
    definition = LoopDefinition(
        task="x",
        verifier_kind="deterministic",
        verifier_commands=["first", "second"],
        gate_policy="auto",
    )
    commands = []
    node = make_verifier_node(
        definition,
        command_runner=lambda command: commands.append(command) is None and (0, "", ""),
    )
    assert node({"run_id": "r"})["verifier"]["verdict"] == "pass"
    assert commands == ["first", "second"]

    failing = make_verifier_node(
        definition,
        command_runner=lambda command: (1 if command == "second" else 0, "", "failed"),
    )({"run_id": "r"})["verifier"]
    assert failing["verdict"] == "fail"
    assert failing["evidence"]["checks"][1]["command"] == "second"


def test_run_deterministic_verifier_evidence():
    passed, evidence = run_deterministic_verifier("x", runner=lambda cmd: (2, "out", "err"))
    assert passed is False
    assert evidence["exit_code"] == 2
    assert evidence["stdout_tail"] == "out"


def test_weak_oracle_gated_verdict():
    definition = LoopDefinition(task="x", verifier_kind="llm_judge", gate_policy="auto")
    node = make_verifier_node(
        definition,
        invoke=lambda target, request: TurnResponse(
            "pass", request.model, target.family, "fake", True
        ),
    )
    update = node({"run_id": "r"})
    assert update["verifier"]["verdict"] == "pass"
    assert update["verifier"]["gate_policy"] == "human-gated"


# --- oracle-pin integrity --------------------------------------------------


def test_oracle_pins_match(tmp_path):
    f = tmp_path / "oracle.py"
    f.write_text("print('hi')\n")
    pins = {str(f): hash_file(str(f))}
    ok, mismatches = check_oracle_pins(pins)
    assert ok and mismatches == []


def test_oracle_pins_mismatch_detected(tmp_path):
    f = tmp_path / "oracle.py"
    f.write_text("print('hi')\n")
    pins = {str(f): "deadbeef"}  # wrong hash
    ok, mismatches = check_oracle_pins(pins)
    assert not ok
    assert mismatches[0]["path"] == str(f)


def test_tier1_oracle_mismatch_fails_and_gates():
    definition = LoopDefinition(
        task="x", verifier_kind="deterministic", verifier_command="true", gate_policy="auto"
    )
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "verifier-test")
    node = make_verifier_node(
        definition,
        trace=trace,
        oracle_pins={"/nonexistent/test_x.py": "abc123"},
        command_runner=lambda cmd: (0, "", ""),
    )
    update = node({"run_id": run_id})

    assert update["verifier"]["verdict"] == "fail"
    assert update["verifier"]["gate_policy"] == "human-gated"
    assert "oracle_pin_mismatches" in update["verifier"]["evidence"]
    # the deterministic command must NOT have decided the verdict
    assert "exit_code" not in update["verifier"]["evidence"]


def test_contract_oracle_pins_are_checked_on_each_tier1_invocation(tmp_path):
    from aido.loop_contract import contract_to_knobs, parse_contract, validate_contract

    oracle = tmp_path / "oracle.py"
    oracle.write_text("baseline")
    contract = parse_contract(
        "## Goal\nClear goal.\n\noracle_pins: [oracle.py]\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    assert validate_contract(contract, repo_root=tmp_path).ok
    definition = LoopDefinition(task=contract.goal, **contract_to_knobs(contract))
    node = make_verifier_node(definition, command_runner=lambda command: (0, "", ""))
    assert node({"run_id": "r"})["verifier"]["verdict"] == "pass"

    oracle.write_text("mutated")
    result = node({"run_id": "r"})["verifier"]
    assert result["verdict"] == "fail"
    assert result["gate_policy"] == "human-gated"
    mismatch = result["evidence"]["oracle_pin_mismatches"][0]
    assert mismatch["path"] == "oracle.py"
    assert mismatch["expected"] != mismatch["actual"]
