"""Tests for the token-budget hard-stop + contract-loop composition (TASK-0 T-2.3).

A budget-capped run halts with partial state and a budget-exhausted escalation
observation; a passing verifier ends the loop; the executor→verifier→routing
composition drives the durable spine end to end.
"""

from __future__ import annotations

import time

import pytest
import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.loop_config import LoopDefinition
from aido.loop_runner import make_iteration_node, run_contract_loop
from aido.run_trace import RunTrace, ensure_schema, new_run_id


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return RunTrace(engine)


def _executor(output_tokens=100, content="work"):
    """Fake executor NodeFn: returns a payload with a usage token count."""

    def node(state):
        return {
            "done": False,
            "payload": {"last_output": content, "usage": {"output_tokens": output_tokens}},
        }

    return node


def _verifier(verdict="fail"):
    def node(state):
        return {"verifier": {"tier": 1, "verdict": verdict, "gate_policy": "auto"}}

    return node


def test_budget_hard_stop_halts_with_partial_state():
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "budget-test")
    definition = LoopDefinition(task="x", token_budget=250, max_iterations=100)

    final = run_contract_loop(
        definition,
        run_id=run_id,
        trace=trace,
        checkpointer=MemorySaver(),
        executor=_executor(output_tokens=100),
        verifier=_verifier("fail"),  # never passes → only the budget can stop it
    )

    assert final["done"] is True
    assert final["payload"]["halt_reason"] == "token_budget"
    assert final["payload"]["tokens_used"] >= 250
    # never runs the whole 100 iterations — budget stops it after ~3
    assert final["iteration"] <= 4
    kinds = [e.obs_type for e in trace.get_events(run_id)]
    assert "escalation" in kinds


def test_verifier_pass_ends_loop():
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "budget-test")
    definition = LoopDefinition(task="x", max_iterations=10)

    final = run_contract_loop(
        definition,
        run_id=run_id,
        trace=trace,
        checkpointer=MemorySaver(),
        executor=_executor(),
        verifier=_verifier("pass"),
    )
    assert final["done"] is True
    assert final["iteration"] == 1  # passed on the first check


def test_no_budget_runs_to_max_iterations():
    definition = LoopDefinition(task="x", max_iterations=3)  # no token_budget
    final = run_contract_loop(
        definition,
        run_id=new_run_id(),
        checkpointer=MemorySaver(),
        executor=_executor(output_tokens=999999),  # huge, but no budget set
        verifier=_verifier("fail"),
    )
    assert final["iteration"] == 3
    assert final["payload"].get("halt_reason") is None


def test_tokens_accumulate_in_payload():
    definition = LoopDefinition(task="x", max_iterations=3)
    node = make_iteration_node(
        definition, executor=_executor(output_tokens=50), verifier=_verifier("fail")
    )
    s1 = node({"run_id": "r", "payload": {"tokens_used": 0}})
    assert s1["payload"]["tokens_used"] == 50
    s2 = node({"run_id": "r", "payload": s1["payload"]})
    assert s2["payload"]["tokens_used"] == 100


def test_token_budget_is_lowered_to_existing_model_cost_rate(monkeypatch):
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return _executor()

    monkeypatch.setattr("aido.loop_executor.make_agent_sdk_executor", factory)
    definition = LoopDefinition(
        task="x", model="claude-sonnet-4-6", token_budget=1000, verifier_kind="none"
    )
    make_iteration_node(definition, verifier=_verifier())
    assert captured["max_budget_usd"] == pytest.approx(0.015)


def test_explicit_cost_budget_tightens_token_derived_cap(monkeypatch):
    captured = {}

    def factory(**kwargs):
        captured.update(kwargs)
        return _executor()

    monkeypatch.setattr("aido.loop_executor.make_agent_sdk_executor", factory)
    definition = LoopDefinition(
        task="x",
        model="claude-sonnet-4-6",
        token_budget=1000,
        cost_budget=0.01,
        verifier_kind="none",
    )
    make_iteration_node(definition, verifier=_verifier())
    assert captured["max_budget_usd"] == pytest.approx(0.01)


def test_sdk_budget_exhaustion_halts_with_partial_state_and_escalation():
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "budget-test")
    definition = LoopDefinition(task="x", max_iterations=10)
    node = make_iteration_node(
        definition,
        trace=trace,
        executor=lambda state: {
            "done": True,
            "payload": {
                "last_output": "partial work",
                "budget_exhausted": True,
                "stop_reason": "error_max_budget_usd",
            },
        },
        verifier=_verifier("pass"),
    )
    result = node({"run_id": run_id, "payload": {"tokens_used": 0}})
    assert result["done"] is True
    assert result["payload"]["last_output"] == "partial work"
    assert result["payload"]["terminal_outcome"] == "halted_budget"
    assert any(event.name == "budget-exhausted" for event in trace.get_events(run_id))


def test_run_wall_clock_halts_at_boundary_and_escalates():
    times = iter((10.0, 12.1))
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "wall-clock-test")
    definition = LoopDefinition(task="x", wall_clock_s=2.0)
    node = make_iteration_node(
        definition,
        trace=trace,
        executor=_executor(content="partial work"),
        verifier=_verifier("fail"),
        clock=lambda: next(times),
    )
    result = node({"run_id": run_id, "payload": {"tokens_used": 0}})
    assert result["done"] is True
    assert result["payload"]["last_output"] == "partial work"
    assert result["payload"]["terminal_outcome"] == "halted_timeout"
    assert any(event.name == "wall-clock-exhausted" for event in trace.get_events(run_id))


def test_reconstructed_node_restores_durable_absolute_deadline():
    now = [0.0]
    definition = LoopDefinition(task="x", wall_clock_s=5)
    first_node = make_iteration_node(
        definition,
        executor=_executor(output_tokens=0),
        verifier=_verifier("fail"),
        clock=lambda: now[0],
    )
    first = first_node({"run_id": "durable-deadline", "iteration": 0, "payload": {}})
    assert first["payload"]["run_deadline_epoch_s"] == 5.0

    now[0] = 6.0
    reconstructed = make_iteration_node(
        definition,
        executor=_executor(output_tokens=0),
        verifier=_verifier("fail"),
        clock=lambda: now[0],
    )
    result = reconstructed(
        {"run_id": "durable-deadline", "iteration": 1, "payload": first["payload"]}
    )
    assert result["done"] is True
    assert result["payload"]["terminal_outcome"] == "halted_timeout"


def test_stage_watchdog_terminates_hung_runner_and_releases_claim_once():
    from aido.loop_executor import ExecutorTurn, make_agent_sdk_executor

    def hung_runner(prompt, *, model, system_prompt, max_turns):
        time.sleep(5)
        return ExecutorTurn("late", model, "fake", True)

    executor = make_agent_sdk_executor(
        model="sonnet",
        runner=hung_runner,
        stage_timeout_s=0.02,
        family_available=lambda *args, **kwargs: None,
    )
    released = []
    definition = LoopDefinition(task="x", wall_clock_s=10, stage_timeout_s=0.02)
    node = make_iteration_node(
        definition,
        executor=executor,
        verifier=_verifier("pass"),
        release_claim=released.append,
    )
    started = time.monotonic()
    result = node({"run_id": "run-hung", "payload": {"partial_marker": "kept"}})
    elapsed = time.monotonic() - started
    assert elapsed < 0.5
    assert result["done"] is True
    assert result["payload"]["terminal_outcome"] == "halted_timeout"
    assert result["payload"]["partial_marker"] == "kept"
    assert released == ["run-hung"]


def test_production_gemini_adapter_timeout_skips_fallback_and_verifier(monkeypatch):
    from aido.auth import AuthRoute
    from aido.backends import _run_cli_turn
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend
    from aido.backends.turn import TurnResponse, TurnStopReason
    from aido.dispatch import AuthorizedTurn
    from aido.families import Family
    from aido.loop_executor import make_agent_sdk_executor

    verifier_calls = []
    fallback_calls = []
    released = []

    def verifier(state):
        verifier_calls.append(state)

    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "production-timeout")

    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: ".")
    monkeypatch.setattr(
        _run_cli_turn,
        "_run_cli_turn",
        lambda **kwargs: TurnResponse(
            "",
            kwargs["request"].model,
            Family.GEMINI,
            "gemini",
            False,
            error="transport diagnostic whose wording is irrelevant",
            stop_reason=TurnStopReason.TIMEOUT,
        ),
    )

    def invoke(target, request):
        def fallback():
            fallback_calls.append("called")
            return TurnResponse("fallback", request.model, Family.GEMINI, "gemini-api", True)

        turn = AuthorizedTurn._create(target, request, AuthRoute.SUBSCRIPTION_OAUTH, {}, fallback)
        return _GeminiCLIBackend()._invoke(turn)

    executor = make_agent_sdk_executor(
        model="flash",
        invoke=invoke,
        stage_timeout_s=0.02,
        family_available=lambda *args, **kwargs: None,
    )
    node = make_iteration_node(
        LoopDefinition(task="x", stage_timeout_s=0.02),
        trace=trace,
        executor=executor,
        verifier=verifier,
        release_claim=released.append,
    )
    result = node({"run_id": run_id, "payload": {"partial_marker": "kept"}})
    assert result["done"] is True
    assert result["payload"]["terminal_outcome"] == "halted_timeout"
    assert result["payload"]["partial_marker"] == "kept"
    assert fallback_calls == []
    assert verifier_calls == []
    assert released == [run_id]
    assert any(event.name == "stage-timeout" for event in trace.get_events(run_id))
