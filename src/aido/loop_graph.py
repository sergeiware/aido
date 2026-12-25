"""Durable loop graph — the TASK-0 loop engine's headless, resumable spine (T-1.1).

A minimal, durable LangGraph loop: a pluggable executor node runs each iteration, the
graph checkpoints after every node, and a killed run resumes from its last checkpoint via
the shared aido checkpointer (Postgres-first when ``AIDO_DB_DSN`` is set — the ratified D-2
"reuse aido's checkpointer" — SQLite fallback otherwise). Every iteration appends a typed
``node`` observation to the RunTrace (T-1.3), so the durable spine and the observability
backbone are wired together from day one.

The executor node is **injected** (``node_fn``), not hardcoded, so the durable spine is
testable without the Claude Agent SDK: T-1.2 plugs the real Agent SDK executor into this
same seam. The loop stops when the executor reports ``done`` or ``max_iterations`` is hit.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

#: The injected loop-body executor: receives the current state, returns a partial
#: update dict. A ``done=True`` in the return ends the loop. (T-1.2 supplies the
#: real Agent SDK executor; tests supply a stub.)
NodeFn = Callable[["LoopState"], dict[str, Any]]


class LoopState(TypedDict, total=False):
    """Durable loop state (checkpointed after each node)."""

    run_id: str
    iteration: int
    max_iterations: int
    done: bool
    payload: dict[str, Any]


def build_loop_graph(
    node_fn: NodeFn,
    *,
    checkpointer: Any | None = None,
    trace: Any | None = None,
):
    """Compile a durable loop graph around ``node_fn``.

    :param node_fn: the injected loop-body executor.
    :param checkpointer: a LangGraph checkpointer; defaults to aido's shared
        Postgres-first checkpointer (``graphs._get_checkpointer()``).
    :param trace: an optional :class:`aido.run_trace.RunTrace` — each iteration
        appends a ``node`` observation when a ``run_id`` is in state.
    """
    if checkpointer is None:
        from aido.graphs import _get_checkpointer

        checkpointer = _get_checkpointer()

    def _body(state: LoopState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 0)) + 1
        result = node_fn(state) or {}
        done = bool(result.get("done", False))
        run_id = state.get("run_id")
        if trace is not None and run_id:
            trace.append(
                run_id,
                "node",
                f"iteration-{iteration}",
                attributes={"iteration": iteration, "done": done},
            )
        update: dict[str, Any] = {"iteration": iteration, "done": done}
        payload = result.get("payload")
        if payload is not None:
            update["payload"] = {**state.get("payload", {}), **payload}
        return update

    def _should_continue(state: LoopState) -> str:
        if state.get("done"):
            return "stop"
        if (state.get("payload") or {}).get("cursor") == "PAUSED":
            return "stop"
        if int(state.get("iteration", 0)) >= int(state.get("max_iterations", 10)):
            return "stop"
        return "continue"

    graph = StateGraph(LoopState)
    graph.add_node("body", _body)
    graph.add_edge(START, "body")
    graph.add_conditional_edges(
        "body",
        _should_continue,
        {"continue": "body", "stop": END},
    )
    return graph.compile(checkpointer=checkpointer)


def run_loop(
    node_fn: NodeFn,
    *,
    run_id: str,
    max_iterations: int = 10,
    checkpointer: Any | None = None,
    trace: Any | None = None,
    initial_payload: dict[str, Any] | None = None,
) -> LoopState:
    """Run a durable loop headless to completion (or ``max_iterations``).

    The ``run_id`` is the checkpoint thread id, so re-invoking :func:`run_loop`
    with the same ``run_id`` after a kill resumes from the last checkpoint.
    """
    app = build_loop_graph(node_fn, checkpointer=checkpointer, trace=trace)
    config = {"configurable": {"thread_id": run_id}}
    initial: LoopState = {
        "run_id": run_id,
        "iteration": 0,
        "max_iterations": max_iterations,
        "done": False,
        "payload": initial_payload or {},
    }
    # recursion_limit must clear max_iterations body-runs + the routing steps
    config["recursion_limit"] = max_iterations * 2 + 10
    return app.invoke(initial, config=config)


def resume_loop(
    node_fn: NodeFn, *, run_id: str, checkpointer: Any, trace: Any | None = None
) -> LoopState:
    """Resume an existing compatible checkpoint thread without fresh input.

    ``None`` is deliberate: LangGraph restores the durable payload instead of
    merging a fresh initial state (which could replay completed side effects).
    """
    app = build_loop_graph(node_fn, checkpointer=checkpointer, trace=trace)
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 1000}
    snapshot = app.get_state(config)
    values = getattr(snapshot, "values", None)
    if not values or values.get("run_id") != run_id:
        raise ValueError(f"No compatible loop checkpoint for {run_id!r}")
    if values.get("done"):
        raise ValueError(f"Loop run {run_id!r} is already terminal")
    payload = values.get("payload") or {}
    if payload.get("cursor") == "PAUSED":
        # A paused graph ended deliberately with no pending task.  Re-entering
        # its body lets the audit node either consume a disposition or expire.
        app.update_state(
            snapshot.config,
            {"payload": {**payload, "cursor": "RESUMING"}},
            as_node="body",
        )
    return app.invoke(None, config=config)
