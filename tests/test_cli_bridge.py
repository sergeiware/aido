"""Regression tests for the capability-attenuated messages-to-CLI bridge."""

from __future__ import annotations

import pytest

from aido.auth import AuthConfigError, CallTarget, Operation
from aido.backends.turn import TurnRequest, TurnResponse
from aido.cli_backends import invoke_claude, invoke_gemini
from aido.dispatch import Dispatcher, build_authorized_invoke
from aido.families import Family
from aido.research.backends import CLIBridgeBackend, UnsupportedOperationError


def test_bridge_converts_typed_messages_through_one_narrow_callable() -> None:
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse("answer", request.model, target.family, "claude-code", True)

    bridge = CLIBridgeBackend(invoke, family=Family.CLAUDE)
    response = bridge.create(
        model="sonnet",
        messages=[{"role": "user", "content": [{"type": "text", "text": "question"}]}],
        system="system",
        max_tokens=100,
    )
    assert response.content[0].type == "text"
    assert response.content[0].text == "answer"
    assert response.model == "sonnet"
    assert response.success
    assert response.error is None
    assert response.usage is None
    assert calls == [
        (
            CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages"),
            TurnRequest("system\n\nquestion", "sonnet", max_turns=1),
        )
    ]


@pytest.mark.parametrize(
    ("messages", "expected_prompt"),
    [
        ([], ""),
        ([{"role": "user", "content": [{"type": "image", "text": "ignored"}]}], ""),
        ([{"role": "user", "content": [{"type": "image"}]}], ""),
        ([{"role": "user", "content": ["text"]}], ""),
    ],
)
def test_bridge_omits_non_text_blocks_without_changing_the_request(
    messages: list[dict], expected_prompt: str
) -> None:
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse("answer", request.model, target.family, "claude-code", True)

    bridge = CLIBridgeBackend(invoke, family=Family.CLAUDE)
    bridge.create(model="sonnet", messages=messages, max_tokens=100)
    assert calls == [
        (
            CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages"),
            TurnRequest(expected_prompt, "sonnet", max_turns=1),
        )
    ]


def test_bridge_preserves_failed_authorized_response_fields() -> None:
    bridge = CLIBridgeBackend(
        lambda target, request: TurnResponse(
            "", "resolved-model", target.family, "adapter", False, "refused", {"input": 2}
        ),
        family=Family.CLAUDE,
    )
    response = bridge.create(
        model="requested-model",
        messages=[{"role": "user", "content": "question"}],
        max_tokens=100,
    )
    assert response.content[0].text == ""
    assert response.model == "resolved-model"
    assert not response.success
    assert response.error == "refused"
    assert response.usage == {"input": 2}


def test_bridge_public_surface_has_no_stronger_authority() -> None:
    bridge = CLIBridgeBackend(
        lambda target, request: TurnResponse("", request.model, target.family, "test", False),
        family=Family.CLAUDE,
    )
    public = [name.lower() for name in dir(bridge) if not name.startswith("_")]
    assert not any(word in name for name in public for word in ("adapter", "grant", "credential"))
    assert bridge.capabilities.supports_structured_output is True


def test_bridge_batch_refusal_names_bound_family() -> None:
    bridge = CLIBridgeBackend(
        lambda target, request: TurnResponse("", request.model, target.family, "test", False),
        family=Family.GEMINI,
    )
    with pytest.raises(UnsupportedOperationError, match="gemini"):
        bridge.batch_create([])


def test_bridge_refusal_does_not_reach_an_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    class Adapter:
        def _invoke(self, turn):
            calls.append(turn)
            return TurnResponse("", turn.request.model, turn.target.family, "spy", True)

    monkeypatch.setattr("aido.auth._claude_oauth_available", lambda: False)
    bridge = CLIBridgeBackend(
        build_authorized_invoke(Dispatcher({Family.CLAUDE: Adapter()}), profile="personal-cli"),
        family=Family.CLAUDE,
    )
    with pytest.raises(AuthConfigError):
        bridge.create(
            model="sonnet",
            messages=[{"role": "user", "content": "question"}],
            max_tokens=100,
        )
    assert calls == []


@pytest.mark.parametrize(
    ("wrapper", "family", "kwargs", "expected_request"),
    [
        (
            invoke_claude,
            Family.CLAUDE,
            {
                "max_turns": 2,
                "system_prompt": "system",
                "allowed_tools": ["read", "write"],
                "timeout_s": 17,
                "effort": "high",
            },
            TurnRequest(
                "prompt",
                "model",
                system_prompt="system",
                max_turns=2,
                effort="high",
                allowed_tools=("read", "write"),
                timeout_s=17,
            ),
        ),
        (
            invoke_gemini,
            Family.GEMINI,
            {"timeout_s": 17},
            TurnRequest("prompt", "model", timeout_s=17),
        ),
    ],
)
def test_retained_wrappers_are_one_authorized_invoke_delegation(
    monkeypatch: pytest.MonkeyPatch,
    wrapper,
    family: Family,
    kwargs: dict,
    expected_request: TurnRequest,
) -> None:
    calls: list[tuple[CallTarget, object]] = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse("answer", request.model, target.family, "adapter", True)

    monkeypatch.setattr("aido.cli_backends._authorized_invoke", invoke)
    response = wrapper("prompt", model="model", **kwargs)
    assert response.content == "answer"
    assert response.model == "model"
    assert response.backend == "adapter"
    assert response.success
    assert response.error is None
    assert response.usage is None
    assert calls == [
        (
            CallTarget(family, Operation.GENERAL, "model", "messages"),
            expected_request,
        )
    ]


@pytest.mark.parametrize(
    ("wrapper", "family", "model"),
    [(invoke_claude, Family.CLAUDE, "sonnet"), (invoke_gemini, Family.GEMINI, "pro")],
)
def test_retained_wrapper_defaults_are_authorized_and_lossless(
    monkeypatch: pytest.MonkeyPatch, wrapper, family: Family, model: str
) -> None:
    calls: list[tuple[CallTarget, object]] = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse(
            "", request.model, target.family, "adapter", False, "refused", {"in": 1}
        )

    monkeypatch.setattr("aido.cli_backends._authorized_invoke", invoke)
    response = wrapper("prompt")
    assert calls == [
        (
            CallTarget(family, Operation.GENERAL, model, "messages"),
            TurnRequest("prompt", model),
        )
    ]
    assert response.content == ""
    assert response.model == model
    assert not response.success
    assert response.error == "refused"
    assert response.usage == {"in": 1}
