"""Narrow model-call helpers for nodes that receive ``AuthorizedInvoke``."""

from __future__ import annotations

from collections.abc import Callable

from aido.auth import CallTarget, Operation
from aido.backends.turn import TurnRequest
from aido.cli_backends import CLIResponse
from aido.dispatch import AuthorizedInvoke
from aido.families import Family


def call_turn(
    invoke: AuthorizedInvoke | None,
    prompt: str,
    *,
    family: Family,
    model: str,
    max_turns: int = 1,
    system_prompt: str | None = None,
    allowed_tools: list[str] | None = None,
    timeout_s: float | None = None,
    deadline_epoch_s: float | None = None,
    effort: str | None = None,
    max_budget_usd: float | None = None,
) -> CLIResponse:
    """Call one fixed-family messages turn through the authorized capability."""
    if invoke is None:
        from aido.dispatch import build_authorized_invoke, build_dispatcher

        invoke = build_authorized_invoke(build_dispatcher())
    response = invoke(
        CallTarget(family, Operation.GENERAL, model, "messages"),
        TurnRequest(
            prompt,
            model,
            system_prompt=system_prompt,
            max_turns=max_turns,
            effort=effort,
            allowed_tools=tuple(allowed_tools) if allowed_tools else None,
            timeout_s=timeout_s,
            deadline_epoch_s=deadline_epoch_s,
            max_budget_usd=max_budget_usd,
        ),
    )
    return CLIResponse(
        content=response.content,
        model=response.model,
        backend=response.backend,
        success=response.success,
        error=response.error,
        usage=response.usage,
        stop_reason=(
            response.stop_reason
            or (
                (response.parsed or {}).get("subtype")
                if isinstance(response.parsed, dict)
                else None
            )
        ),
    )


def make_family_caller(
    invoke: AuthorizedInvoke | None, family: Family
) -> Callable[..., CLIResponse]:
    """Bind a family while retaining only the narrow authorized capability."""

    def caller(prompt: str, **kwargs: object) -> CLIResponse:
        return call_turn(invoke, prompt, family=family, **kwargs)  # type: ignore[arg-type]

    return caller
