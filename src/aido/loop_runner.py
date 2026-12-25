"""Contract-driven loop composition + token-budget hard-stop (TASK-0 T-2.3).

Composes the three Phase-1/2 seams into one durable loop iteration:

    executor (act)  →  verifier (check)  →  budget/verdict routing (stop?)

around the :func:`aido.loop_graph.run_loop` durable spine. A :class:`~aido.loop_config.LoopDefinition`
supplies every knob. The token budget is a **hard stop**: when a run reaches its
resolved budget the loop halts and emits partial state (never a silent stop),
recording a ``budget-exhausted`` escalation observation in the RunTrace. The
executor also lowers the per-turn caps onto the Agent SDK's own ``max_turns`` /
``max_budget_usd`` options (T-2.3), so cost is bounded at the executor, not only
here post-hoc.

Cumulative token usage is carried in ``payload["tokens_used"]`` so it survives
checkpoint/resume with the rest of the durable state.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from aido.loop_config import LoopDefinition


def _turn_output_tokens(exec_payload: dict[str, Any]) -> int:
    usage = exec_payload.get("usage") or {}
    return int(usage.get("output_tokens", 0) or 0)


class MissingModelRateError(ValueError):
    """A token budget cannot be lowered because its model has no configured rate."""


def resolve_max_budget_usd(definition: LoopDefinition) -> float | None:
    """Lower token/cost bounds to the tightest SDK-side USD cap."""
    derived = None
    if definition.token_budget is not None:
        from aido.loop_executor import resolve_executor_model
        from aido.tracking.usage_db import output_token_budget_cost

        model = resolve_executor_model(definition.model)
        derived = output_token_budget_cost(model, definition.token_budget)
        if derived is None:
            raise MissingModelRateError(f"no configured cost rate for model {model!r}")
    if definition.cost_budget is None:
        return derived
    if derived is None:
        return definition.cost_budget
    return min(definition.cost_budget, derived)


def _no_op_release_claim(run_id: str) -> None:
    return None


def resolve_iteration_seams(
    definition: LoopDefinition,
    *,
    trace: Any | None = None,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    invoke: Any | None = None,
) -> tuple[Callable[[dict[str, Any]], dict[str, Any]], Callable[[dict[str, Any]], dict[str, Any]]]:
    """Return the executor and verifier an iteration runs, building any not supplied.

    The default executor is the Agent SDK executor with SDK-side caps lowered; the
    default verifier is the tier verifier built from ``definition``.
    """
    if (executor is None or verifier is None) and invoke is None:
        from aido.dispatch import build_authorized_invoke, build_dispatcher

        invoke = build_authorized_invoke(build_dispatcher())
    if executor is None:
        from aido.loop_executor import make_agent_sdk_executor

        executor = make_agent_sdk_executor(
            model=definition.model,
            trace=trace,
            max_budget_usd=resolve_max_budget_usd(definition),
            invoke=invoke,
            stage_timeout_s=definition.stage_timeout_s or definition.wall_clock_s,
        )
    if verifier is None:
        from aido.nodes.verifier import make_verifier_node

        verifier = make_verifier_node(definition, trace=trace, invoke=invoke)
    return executor, verifier


def make_iteration_node(
    definition: LoopDefinition,
    *,
    trace: Any | None = None,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    invoke: Any | None = None,
    release_claim: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a composed loop-iteration node (executor → verifier → routing).

    :param executor: a loop_graph ``NodeFn`` (defaults to the Agent SDK executor
        built from ``definition``, with SDK-side caps lowered).
    :param verifier: a verifier ``NodeFn`` (defaults to the tier verifier built
        from ``definition``).

    Returns a node that runs one act→check iteration, accumulates token spend,
    hard-stops on the budget, and sets ``done`` when the verifier passes. An executor
    payload that already carries a ``terminal_outcome`` ends the iteration before the
    verifier runs.
    """
    executor, verifier = resolve_iteration_seams(
        definition, trace=trace, executor=executor, verifier=verifier, invoke=invoke
    )

    budget = definition.token_budget
    wall_clock_s = definition.wall_clock_s
    stage_timeout_s = definition.stage_timeout_s
    release = release_claim or _no_op_release_claim

    def _escalate(run_id: str | None, name: str, attributes: dict[str, Any]) -> None:
        if trace is not None and run_id:
            trace.append(run_id, "escalation", name, attributes=attributes)

    def _timeout_payload(
        run_id: str | None, payload: dict[str, Any], *, reason: str, elapsed: float | None = None
    ) -> dict[str, Any]:
        attributes = {"wall_clock_s": wall_clock_s, "reason": reason}
        if elapsed is not None:
            attributes["elapsed_s"] = elapsed
        _escalate(run_id, "wall-clock-exhausted", attributes)
        if reason == "stage_timeout":
            _escalate(
                run_id,
                "stage-timeout",
                {"stage_timeout_s": stage_timeout_s or definition.wall_clock_s},
            )
        if run_id:
            release(run_id)
        return {
            **payload,
            "halt_reason": reason,
            "terminal_outcome": "halted_timeout",
        }

    def _iteration(state: dict[str, Any]) -> dict[str, Any]:
        run_id = state.get("run_id")
        payload = state.get("payload", {}) or {}
        used = int(payload.get("tokens_used", 0) or 0)
        deadline = payload.get("run_deadline_epoch_s")
        stage_deadline = payload.get("stage_deadline_epoch_s")
        if stage_timeout_s is not None and stage_deadline is None:
            stage_deadline = clock() + stage_timeout_s
        if wall_clock_s is not None and deadline is None:
            deadline = clock() + wall_clock_s
        durable_payload = dict(payload)
        if deadline is not None:
            durable_payload["run_deadline_epoch_s"] = deadline
        if stage_deadline is not None:
            durable_payload["stage_deadline_epoch_s"] = stage_deadline

        if stage_deadline is not None:
            now = clock()
            if now >= float(stage_deadline):
                return {
                    "done": True,
                    "payload": _timeout_payload(
                        run_id,
                        durable_payload,
                        reason="stage_timeout",
                        elapsed=stage_timeout_s + now - float(stage_deadline),
                    ),
                }

        if wall_clock_s is not None and int(state.get("iteration", 0)) > 0:
            now = clock()
            elapsed = wall_clock_s + now - float(deadline)
            if now >= float(deadline):
                return {
                    "done": True,
                    "payload": _timeout_payload(
                        run_id, durable_payload, reason="wall_clock", elapsed=elapsed
                    ),
                }

        # Hard-stop BEFORE acting: never begin a turn we cannot afford.
        if budget is not None and used >= budget:
            if trace is not None and run_id:
                trace.append(
                    run_id,
                    "escalation",
                    "budget-exhausted",
                    attributes={"tokens_used": used, "token_budget": budget},
                )
            return {
                "done": True,
                "payload": {
                    **durable_payload,
                    "halt_reason": "token_budget",
                    "tokens_used": used,
                },
            }

        exec_update = executor({**state, "payload": durable_payload})
        exec_payload = exec_update.get("payload", {}) or {}
        used += _turn_output_tokens(exec_payload)

        if stage_deadline is not None:
            now = clock()
            if now >= float(stage_deadline):
                return {
                    "done": True,
                    "payload": _timeout_payload(
                        run_id,
                        {**durable_payload, **exec_payload, "tokens_used": used},
                        reason="stage_timeout",
                        elapsed=stage_timeout_s + now - float(stage_deadline),
                    ),
                }

        executor_terminal = exec_payload.get("terminal_outcome")
        if executor_terminal is not None:
            if executor_terminal == "halted_timeout":
                if run_id:
                    release(run_id)
                _escalate(
                    run_id,
                    "stage-timeout",
                    {"stage_timeout_s": stage_timeout_s or definition.wall_clock_s},
                )
            return {
                "done": True,
                "payload": {
                    **durable_payload,
                    **exec_payload,
                    "tokens_used": used,
                },
            }

        if exec_payload.get("budget_exhausted"):
            _escalate(
                run_id,
                "budget-exhausted",
                {"stop_reason": exec_payload.get("stop_reason"), "tokens_used": used},
            )
            return {
                "done": True,
                "payload": {
                    **exec_payload,
                    **durable_payload,
                    "tokens_used": used,
                    "halt_reason": "sdk_budget",
                    "terminal_outcome": "halted_budget",
                },
            }

        ver_update = verifier({**state, "payload": {**durable_payload, **exec_payload}})
        verifier_result = ver_update.get("verifier", {})
        verdict = verifier_result.get("verdict")
        done = verdict == "pass"

        if wall_clock_s is not None:
            now = clock()
            elapsed = wall_clock_s + now - float(deadline)
            if now >= float(deadline):
                partial = {
                    **durable_payload,
                    **{k: v for k, v in exec_payload.items() if k != "usage"},
                    "verifier": verifier_result,
                    "tokens_used": used,
                }
                return {
                    "done": True,
                    "payload": _timeout_payload(
                        run_id, partial, reason="wall_clock", elapsed=elapsed
                    ),
                }

        halt_reason = None
        if not done and budget is not None and used >= budget:
            # The turn we just ran tipped us over budget — stop now, partial state.
            done = True
            halt_reason = "token_budget"
            if trace is not None and run_id:
                trace.append(
                    run_id,
                    "escalation",
                    "budget-exhausted",
                    attributes={"tokens_used": used, "token_budget": budget},
                )

        merged = {
            **durable_payload,
            **{k: v for k, v in exec_payload.items() if k != "usage"},
            "verifier": verifier_result,
            "tokens_used": used,
        }
        if halt_reason:
            merged["halt_reason"] = halt_reason
        return {"done": done, "payload": merged}

    return _iteration


def run_contract_loop(
    definition: LoopDefinition,
    *,
    run_id: str,
    trace: Any | None = None,
    checkpointer: Any | None = None,
    executor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    verifier: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    invoke: Any | None = None,
    release_claim: Callable[[str], None] | None = None,
    terminal_recorder: Any | None = None,
    workspace_root: Any | None = None,
) -> dict[str, Any]:
    """Run a composed contract loop to completion (or a hard stop).

    ``definition.loop_mode == "refeed"`` runs the re-feed mode
    (:func:`aido.loop_refeed.run_refeed_loop`), whose no-progress detector reads the
    working tree at ``workspace_root``.
    """
    if definition.loop_mode == "refeed":
        from aido.loop_refeed import run_refeed_loop

        final = run_refeed_loop(
            definition,
            run_id=run_id,
            trace=trace,
            checkpointer=checkpointer,
            executor=executor,
            verifier=verifier,
            invoke=invoke,
            release_claim=release_claim,
            workspace_root=workspace_root,
        )
    else:
        from aido.loop_graph import run_loop

        node = make_iteration_node(
            definition,
            trace=trace,
            executor=executor,
            verifier=verifier,
            invoke=invoke,
            release_claim=release_claim,
        )
        final = run_loop(
            node,
            run_id=run_id,
            max_iterations=definition.max_iterations,
            checkpointer=checkpointer,
            trace=trace,
            initial_payload={
                "task": definition.task,
                "prompt": definition.task,
                "tokens_used": 0,
            },
        )
    # Existing loop paths already make budget/timeout outcomes explicit. Keep
    # this opt-in so legacy loop lifecycle semantics stay unchanged.
    if terminal_recorder is not None:
        from aido.devflow_terminals import derive_terminal_lifecycle

        payload = final.get("payload", {}) or {}
        _, outcome = derive_terminal_lifecycle(final)
        terminal_recorder.record(
            outcome,
            budgets={"tokens_used": payload.get("tokens_used")},
            partial_evidence=payload,
        )
    return final
