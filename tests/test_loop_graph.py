"""Tests for the durable loop graph (TASK-0 Phase 1 / T-1.1).

Reproduction-first behavioral tests of the durable loop spine: runs headless to
completion, stops on the executor's ``done``, integrates RunTrace, and — the core
durability AC — resumes from the last checkpoint after a mid-run failure without
re-executing already-completed iterations (at-least-once semantics: the interrupted
iteration re-runs, committed ones do not).

Uses an injected stub executor (no Agent SDK) and an in-process MemorySaver so the
resume semantics are exercised deterministically without a live DB.
"""

from __future__ import annotations

import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.loop_graph import build_loop_graph, resume_loop, run_loop
from aido.run_trace import RunTrace, new_run_id


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return RunTrace(engine)


def test_loop_runs_to_max_iterations():
    calls: list[int] = []

    def node(state):
        calls.append(state.get("iteration", 0) + 1)
        return {}  # never done

    final = run_loop(node, run_id=new_run_id(), max_iterations=5, checkpointer=MemorySaver())
    assert final["iteration"] == 5
    assert calls == [1, 2, 3, 4, 5]


def test_loop_stops_when_executor_reports_done():
    def node(state):
        return {"done": state.get("iteration", 0) + 1 >= 3}

    final = run_loop(node, run_id=new_run_id(), max_iterations=10, checkpointer=MemorySaver())
    assert final["iteration"] == 3
    assert final["done"] is True


def test_each_iteration_appends_a_node_observation():
    trace = _trace()
    run_id = trace.start_run(new_run_id(), "test-loop")

    def node(state):
        return {}

    run_loop(node, run_id=run_id, max_iterations=4, checkpointer=MemorySaver(), trace=trace)
    events = trace.get_events(run_id)
    assert len(events) == 4
    assert all(e.obs_type == "node" for e in events)
    assert [e.attributes["iteration"] for e in events] == [1, 2, 3, 4]


def test_payload_accumulates_across_iterations():
    def node(state):
        it = state.get("iteration", 0) + 1
        return {"payload": {f"step_{it}": it}}

    final = run_loop(node, run_id=new_run_id(), max_iterations=3, checkpointer=MemorySaver())
    assert final["payload"] == {"step_1": 1, "step_2": 2, "step_3": 3}


def test_durable_resume_does_not_rerun_completed_iterations():
    """Core durability AC: a mid-run failure resumes from the last checkpoint —
    committed iterations are NOT re-executed; the interrupted one re-runs."""
    executed: list[int] = []
    fail_once = {"done": False}
    checkpointer = MemorySaver()
    run_id = new_run_id()

    def node(state):
        it = state.get("iteration", 0) + 1
        executed.append(it)
        if it == 3 and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("simulated crash mid-run")
        return {}

    app = build_loop_graph(node, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 50}
    initial = {"run_id": run_id, "iteration": 0, "max_iterations": 5, "done": False, "payload": {}}

    # first run crashes at iteration 3
    try:
        app.invoke(initial, config=config)
        raise AssertionError("expected the simulated crash")
    except RuntimeError:
        pass

    # resume from the checkpoint (input=None continues the interrupted thread)
    final = app.invoke(None, config=config)

    assert final["iteration"] == 5
    # iterations 1 and 2 committed before the crash → run exactly once (not re-executed)
    assert executed.count(1) == 1
    assert executed.count(2) == 1
    # iteration 3 was the interrupted one → re-executed on resume (at-least-once)
    assert executed.count(3) == 2
    # and the loop completed the remaining iterations
    assert 4 in executed and 5 in executed


def test_build_loop_graph_accepts_injected_checkpointer():
    # smoke: an explicit checkpointer is used (no default-Postgres side effects in tests)
    app = build_loop_graph(lambda s: {}, checkpointer=MemorySaver())
    out = app.invoke(
        {"run_id": "x", "iteration": 0, "max_iterations": 1, "done": False, "payload": {}},
        config={"configurable": {"thread_id": "x"}, "recursion_limit": 10},
    )
    assert out["iteration"] == 1


def test_public_resume_refuses_terminal_thread():
    import pytest

    checkpointer = MemorySaver()
    run_loop(
        lambda _: {"done": True}, run_id="terminal", max_iterations=2, checkpointer=checkpointer
    )
    with pytest.raises(ValueError, match="terminal"):
        resume_loop(lambda _: {}, run_id="terminal", checkpointer=checkpointer)
