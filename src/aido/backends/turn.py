"""Provider-neutral request and response payloads."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from aido.families import Family


@dataclass(frozen=True)
class TurnRequest:
    prompt: str
    model: str
    system_prompt: str | None = None
    max_turns: int = 1
    effort: str | None = None
    allowed_tools: tuple[str, ...] | None = None
    output_schema: dict[str, Any] | None = None
    timeout_s: float | None = None
    deadline_epoch_s: float | None = None
    max_budget_usd: float | None = None


class TurnStopReason(str, Enum):
    """Typed transport stop reasons that affect loop lifecycle."""

    TIMEOUT = "timeout"


@dataclass(frozen=True)
class TurnResponse:
    content: str
    model: str
    family: Family
    backend: str
    success: bool
    error: str | None = None
    usage: dict[str, Any] | None = None
    parsed: Any | None = None
    stop_reason: TurnStopReason | str | None = None


def deadline_expired(request: TurnRequest) -> bool:
    """Whether a request's shared deadline has elapsed."""
    return request.deadline_epoch_s is not None and time.time() >= request.deadline_epoch_s


def remaining_timeout_s(request: TurnRequest, *, default: float = 1800) -> float:
    """Return the positive remainder of a request deadline, never a renewed timeout."""
    if request.deadline_epoch_s is None:
        return request.timeout_s or default
    return max(0.0, request.deadline_epoch_s - time.time())


def timeout_response(
    request: TurnRequest,
    family: Family,
    backend: str,
    prior: TurnResponse | None = None,
) -> TurnResponse:
    """Make the typed terminal result used when no deadline remains."""
    return TurnResponse(
        prior.content if prior is not None else "",
        prior.model if prior is not None else request.model,
        family,
        prior.backend if prior is not None else backend,
        False,
        prior.error if prior is not None else "stage deadline elapsed",
        prior.usage if prior is not None else None,
        prior.parsed if prior is not None else None,
        TurnStopReason.TIMEOUT,
    )


class BackgroundReapError(RuntimeError):
    """A CLI child was reaped by an enclosing background-task supervisor."""
