"""Agent SDK executor node for the loop engine (TASK-0 T-1.2).

The injected, provider-portable executor that plugs into the durable loop spine's
``NodeFn`` seam (:mod:`aido.loop_graph`). It resolves *which model* to run from
config/the shared model registry (never a hardcoded model), resolves *how to
authenticate* from the machine profile's environment (not from code branches),
and runs the agentic turn through the authorized dispatcher capability.

Auth resolution (the four T-1.2 ACs) is a *build-time* guard: :func:`make_agent_sdk_executor`
calls the shared family availability check before returning the node, so a misconfigured
environment **refuses to start the executor** rather than silently routing a run
to metered billing:

* **Personal harness** → the Max-subscription OAuth token (``SUBSCRIPTION_OAUTH``).
* **Work machine** → the configured ``CLAUDE_CODE_USE_*`` provider route
  (``PROVIDER``) — Vertex / Bedrock / Foundry, selected by which env var the
  machine profile set, not by a code branch.
* **A raw ``ANTHROPIC_API_KEY`` with no provider route** → refuse: the SDK would
  otherwise bill per-token silently.
* **Neither an OAuth token nor a provider route** → fail fast with a machine-profile
  configuration error.

Phase 1 runs a single agentic turn (the "act"). The gather / verify stages and
the stop-condition contract are Phase 2 (T-2.x) — wired in here via the injected
``done_detector`` seam without touching the durable spine.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, Protocol

from aido.auth import check_family_available
from aido.backends.turn import TurnStopReason
from aido.dispatch import AuthorizedInvoke
from aido.families import MODEL_FAMILY_REGISTRY, Family, resolve_family
from aido.node_calls import call_turn

# ---------------------------------------------------------------------------
# Model resolution — never hardcoded
# ---------------------------------------------------------------------------


def resolve_executor_model(model: str) -> str | None:
    """Resolve an alias through its family's authoritative concrete-model seam.

    ``None`` explicitly means that the adapter's role profile selects the exact
    model later (currently Codex CLI roles). Raises on an empty/missing model;
    there is deliberately no default.
    """
    if not model:
        raise ValueError(
            "loop executor requires an explicit model (injected, not hardcoded); "
            "got an empty value."
        )
    family = resolve_family(model)
    if family is Family.CLAUDE:
        from aido.research.backends import resolve_claude_model

        resolved = resolve_claude_model(model)
    elif family is Family.GEMINI:
        from aido.gemini.client import _resolve_model

        concrete_model, _ = _resolve_model(model)
        resolved = concrete_model
    else:
        # Codex CLI role profiles select their concrete model outside aido.
        resolved = None
    normalised = model.strip().lower().removeprefix("api:")
    # A resolver returning a registered alias unchanged has not produced an
    # exact model ID. Retain the authored value separately in model_aliases.
    if normalised in MODEL_FAMILY_REGISTRY and resolved == model:
        return None
    return resolved


# ---------------------------------------------------------------------------
# Runner seam — the actual agentic turn
# ---------------------------------------------------------------------------


@dataclass
class ExecutorTurn:
    """The outcome of one executor turn."""

    content: str
    model: str
    backend: str
    success: bool
    error: str | None = None
    usage: dict[str, Any] | None = None
    stop_reason: str | None = None


class StageTimeoutError(TimeoutError):
    """Raised by the in-stage executor watchdog."""


def normalize_sdk_budget_exhaustion(outcome: object) -> bool:
    """Normalize the installed SDK's ``error_max_budget_usd`` result subtype."""
    subtype = (
        outcome.get("subtype") if isinstance(outcome, dict) else getattr(outcome, "subtype", None)
    )
    return subtype == "error_max_budget_usd"


def _run_with_watchdog(
    runner: Runner,
    prompt: str,
    *,
    model: str,
    system_prompt: str | None,
    max_turns: int,
    timeout_s: float,
) -> ExecutorTurn:
    """Run one executor turn in a killable child process."""
    watchdog_deadline = time.monotonic() + max(0.0, timeout_s)
    context = get_context("fork")
    receiver, sender = context.Pipe(duplex=False)

    def _target() -> None:
        try:
            sender.send(
                (
                    True,
                    runner(
                        prompt,
                        model=model,
                        system_prompt=system_prompt,
                        max_turns=max_turns,
                    ),
                )
            )
        except BaseException as error:  # noqa: BLE001 -- transport runner failure to parent
            sender.send((False, error))
        finally:
            sender.close()

    process = context.Process(target=_target)
    process.start()
    sender.close()
    try:
        remaining_s = watchdog_deadline - time.monotonic()
        if remaining_s <= 0 or not receiver.poll(remaining_s):
            process.terminate()
            process.join()
            raise StageTimeoutError(f"stage executor exceeded {timeout_s}s")
        succeeded, value = receiver.recv()
        process.join()
        if not succeeded:
            raise value
        return value
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        receiver.close()


class Runner(Protocol):
    """Runs a single agentic turn. Injected so the executor is testable."""

    def __call__(
        self,
        prompt: str,
        *,
        model: str,
        system_prompt: str | None,
        max_turns: int,
    ) -> ExecutorTurn: ...


def _make_dispatch_runner(
    invoke: AuthorizedInvoke,
    family: Family,
    max_budget_usd: float | None,
    stage_timeout_s: float | None,
) -> Runner:
    """Bind one family-neutral executor to the authorized call capability."""

    def runner(
        prompt: str,
        *,
        model: str,
        system_prompt: str | None,
        max_turns: int,
    ) -> ExecutorTurn:
        deadline_epoch_s = _stage_deadline_epoch_s.get()
        timeout_s = stage_timeout_s
        if deadline_epoch_s is not None:
            timeout_s = max(0.0, deadline_epoch_s - time.time())
        resp = call_turn(
            invoke,
            prompt,
            family=family,
            model=model,
            max_turns=max_turns,
            system_prompt=system_prompt,
            max_budget_usd=max_budget_usd,
            timeout_s=timeout_s,
            deadline_epoch_s=deadline_epoch_s,
        )
        return ExecutorTurn(
            content=resp.content,
            model=resp.model,
            backend=resp.backend,
            success=resp.success,
            error=resp.error,
            usage=resp.usage,
            stop_reason=resp.stop_reason,
        )

    return runner


# ---------------------------------------------------------------------------
# The executor node factory
# ---------------------------------------------------------------------------

#: Detects loop completion from a turn's outcome + current state. Phase 2 injects
#: the contract/verifier-based detector; the Phase-1 default never signals done, so
#: the loop is bounded by ``max_iterations``.
DoneDetector = Callable[["ExecutorTurn", dict[str, Any]], bool]


_stage_deadline_epoch_s: ContextVar[float | None] = ContextVar(
    "stage_deadline_epoch_s", default=None
)


def _never_done(turn: ExecutorTurn, state: dict[str, Any]) -> bool:
    return False


def make_agent_sdk_executor(
    *,
    model: str,
    trace: Any | None = None,
    runner: Runner | None = None,
    system_prompt: str | None = None,
    max_turns: int = 1,
    done_detector: DoneDetector | None = None,
    max_budget_usd: float | None = None,
    family_available: Callable[..., None] = check_family_available,
    profile: str | None = None,
    invoke: AuthorizedInvoke | None = None,
    stage_timeout_s: float | None = None,
):
    """Build the loop-body executor (a ``loop_graph.NodeFn``).

    Auth is resolved **now** (refuse-to-start): a metered-billing hazard or a
    missing route raises here, before the loop runs.

    :param model: the model alias/id to run — injected, never hardcoded.
    :param trace: optional :class:`aido.run_trace.RunTrace`; each turn appends an
        ``agent_call`` observation when a ``run_id`` is in state.
    :param runner: injected turn runner (tests supply a fake). Production calls
        use the authorized dispatcher capability.
    :param done_detector: maps a turn outcome to loop completion (Phase-2 seam).
    :param family_available: injectable non-authorizing availability check used
        at construction time before a concrete turn exists.
    """
    family = resolve_family(model)
    family_available(family, profile=profile)
    resolved_model = resolve_executor_model(model)
    transport_model = resolved_model if resolved_model is not None else model
    if runner is None:
        if invoke is None:
            from aido.dispatch import build_authorized_invoke, build_dispatcher

            invoke = build_authorized_invoke(build_dispatcher())
        runner = _make_dispatch_runner(invoke, family, max_budget_usd, stage_timeout_s)
    detect_done = done_detector or _never_done

    def _executor(state: dict[str, Any]) -> dict[str, Any]:
        run_id = state.get("run_id")
        payload = state.get("payload", {}) or {}
        prompt = payload.get("prompt") or payload.get("task") or ""
        stage_deadline_epoch_s = payload.get("stage_deadline_epoch_s")
        if stage_deadline_epoch_s is None and stage_timeout_s is not None:
            stage_deadline_epoch_s = time.time() + stage_timeout_s
        if stage_deadline_epoch_s is not None and time.time() >= float(stage_deadline_epoch_s):
            return {
                "done": True,
                "payload": {
                    **payload,
                    "halt_reason": "stage_timeout",
                    "terminal_outcome": "halted_timeout",
                },
            }

        if trace is not None and run_id:
            trace.append(
                run_id,
                "agent_call",
                f"{family.value}:{transport_model}",
                attributes={
                    "family": family.value,
                    "model": transport_model,
                    "resolved_model_id": resolved_model,
                },
            )

        try:
            if stage_deadline_epoch_s is not None:
                remaining_s = float(stage_deadline_epoch_s) - time.time()
                token = _stage_deadline_epoch_s.set(float(stage_deadline_epoch_s))
                try:
                    turn = _run_with_watchdog(
                        runner,
                        prompt,
                        model=transport_model,
                        system_prompt=system_prompt,
                        max_turns=max_turns,
                        timeout_s=remaining_s,
                    )
                finally:
                    _stage_deadline_epoch_s.reset(token)
            else:
                turn = runner(
                    prompt,
                    model=transport_model,
                    system_prompt=system_prompt,
                    max_turns=max_turns,
                )
        except StageTimeoutError as error:
            return {
                "done": True,
                "payload": {
                    **payload,
                    "success": False,
                    "error": str(error),
                    "halt_reason": "stage_timeout",
                    "terminal_outcome": "halted_timeout",
                },
            }
        budget_exhausted = normalize_sdk_budget_exhaustion({"subtype": turn.stop_reason})
        if turn.stop_reason == TurnStopReason.TIMEOUT or (
            stage_deadline_epoch_s is not None and time.time() >= float(stage_deadline_epoch_s)
        ):
            return {
                "done": True,
                "payload": {
                    **payload,
                    "stage_deadline_epoch_s": stage_deadline_epoch_s,
                    "last_output": turn.content,
                    "model": turn.model,
                    "backend": turn.backend,
                    "success": False,
                    "error": turn.error,
                    "halt_reason": "stage_timeout",
                    "terminal_outcome": "halted_timeout",
                },
            }
        done = bool(detect_done(turn, state))
        if budget_exhausted:
            done = True
        return {
            "done": done,
            "payload": {
                "stage_deadline_epoch_s": stage_deadline_epoch_s,
                "last_output": turn.content,
                "model": turn.model,
                "backend": turn.backend,
                "success": turn.success,
                "error": turn.error,
                "usage": turn.usage,
                "stop_reason": turn.stop_reason,
                "budget_exhausted": budget_exhausted,
            },
        }

    return _executor
