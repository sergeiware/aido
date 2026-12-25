"""Regression coverage for the node-level authorized invocation seam."""

from __future__ import annotations

import pytest

from aido.auth import CallTarget, Operation
from aido.backends.turn import TurnResponse
from aido.families import Family
from aido.node_calls import call_turn


def test_call_turn_preserves_node_request_fields_through_authorized_invoke() -> None:
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse("answer", request.model, target.family, "spy", True)

    response = call_turn(
        invoke,
        "prompt",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=2,
        system_prompt="system",
        allowed_tools=["mcp__jira"],
        timeout_s=30,
        effort="high",
    )

    assert response.success
    assert response.content == "answer"
    assert len(calls) == 1
    target, request = calls[0]
    assert target == CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages")
    assert request.prompt == "prompt"
    assert request.system_prompt == "system"
    assert request.max_turns == 2
    assert request.allowed_tools == ("mcp__jira",)
    assert request.timeout_s == 30
    assert request.effort == "high"


def test_call_turn_surfaces_authorization_refusal() -> None:
    def refused(target, request):
        raise RuntimeError("resolver refused this family")

    with pytest.raises(RuntimeError, match="resolver refused"):
        call_turn(refused, "prompt", family=Family.GEMINI, model="gemini-3-flash-low")
