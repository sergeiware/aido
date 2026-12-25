from __future__ import annotations

import pickle
from collections.abc import Iterator, Mapping

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aido.auth import (
    AuthConfigError,
    AuthGrant,
    AuthRoute,
    CallTarget,
    GrantMismatchError,
    Operation,
    resolve_auth,
)
from aido.auth import check_family_available as _real_check_family_available
from aido.backends.turn import TurnRequest, TurnResponse, TurnStopReason
from aido.dispatch import AuthorizedTurn, Dispatcher, build_authorized_invoke, build_dispatcher
from aido.families import Family


class _SpyAdapter:
    def __init__(self) -> None:
        self.calls: list[AuthorizedTurn] = []

    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        self.calls.append(turn)
        return TurnResponse("ok", turn.request.model, turn.target.family, "spy", True)


class _FailingThenSuccessfulAdapter(_SpyAdapter):
    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        self.calls.append(turn)
        return TurnResponse(
            "ok" if len(self.calls) == 2 else "",
            turn.request.model,
            turn.target.family,
            "spy",
            len(self.calls) == 2,
        )


class _TimeoutAdapter(_SpyAdapter):
    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        self.calls.append(turn)
        return TurnResponse(
            "",
            turn.request.model,
            turn.target.family,
            "spy",
            False,
            stop_reason=TurnStopReason.TIMEOUT,
        )


class _LookupCountingMapping(Mapping[Family, _SpyAdapter]):
    def __init__(self, values: dict[Family, _SpyAdapter]) -> None:
        self.values = values
        self.lookups = 0

    def __getitem__(self, key: Family) -> _SpyAdapter:
        self.lookups += 1
        return self.values[key]

    def __iter__(self) -> Iterator[Family]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)


def _grant(monkeypatch: pytest.MonkeyPatch):
    # T-1.7 must exercise construction and binding guards with a paid key
    # present, so an accidental ambient-key bypass cannot make them vacuous.
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: "/bin/claude")
    return resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")


def test_dispatch_validates_before_adapter_and_mints_guarded_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _SpyAdapter()
    dispatcher = Dispatcher({Family.CLAUDE: spy})
    grant = _grant(monkeypatch)
    target = CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages")
    request = TurnRequest("prompt", "sonnet")
    assert dispatcher.invoke(grant, target, request).content == "ok"
    turn = spy.calls[0]
    with pytest.raises(TypeError):
        AuthorizedTurn(target, request)
    with pytest.raises(TypeError):
        pickle.dumps(turn)
    with pytest.raises((AttributeError, TypeError)):
        turn.target = target  # type: ignore[misc]
    with pytest.raises(GrantMismatchError, match=r"^grant does not authorize this call target$"):
        dispatcher.invoke(
            grant, CallTarget(Family.CLAUDE, Operation.GENERAL, "other", "messages"), request
        )
    assert len(spy.calls) == 1

    with pytest.raises(GrantMismatchError, match=r"^grant does not authorize this call target$"):
        dispatcher.invoke(grant, target, TurnRequest("prompt", "other"))
    assert len(spy.calls) == 1


def test_replay_across_operations_is_refused_before_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _SpyAdapter()
    dispatcher = Dispatcher({Family.CLAUDE: spy})
    grant = _grant(monkeypatch)
    request = TurnRequest("prompt", "sonnet")
    with pytest.raises(GrantMismatchError):
        dispatcher.invoke(
            grant,
            CallTarget(Family.CLAUDE, Operation.GEMINI_DEEP_RESEARCH, "sonnet", "messages"),
            request,
        )
    assert spy.calls == []


def test_authorized_invoke_resolves_fresh_grants(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _SpyAdapter()
    dispatcher = Dispatcher({Family.CLAUDE: spy})
    invoke = build_authorized_invoke(dispatcher, profile="personal-cli")
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: "/bin/claude")
    target = CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages")
    grants = []
    original_invoke = Dispatcher.invoke

    def observe_grant(self, grant, received_target, request):
        grants.append(grant)
        return original_invoke(self, grant, received_target, request)

    monkeypatch.setattr(Dispatcher, "invoke", observe_grant)
    invoke(target, TurnRequest("first", "sonnet"))
    invoke(target, TurnRequest("second", "sonnet"))
    assert len(spy.calls) == 2
    assert grants[0] is not grants[1]
    assert not [name for name in dir(invoke) if not name.startswith("__")]


def test_dispatcher_copies_registry_and_refuses_before_registry_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _SpyAdapter()
    source = _LookupCountingMapping({Family.CLAUDE: spy})
    dispatcher = Dispatcher(source)
    source.values.clear()
    grant = _grant(monkeypatch)
    request = TurnRequest("prompt", "sonnet")

    before = source.lookups
    with pytest.raises(GrantMismatchError):
        dispatcher.invoke(
            grant,
            CallTarget(Family.CLAUDE, Operation.GENERAL, "other", "messages"),
            request,
        )
    assert source.lookups == before

    assert dispatcher.invoke(
        grant, CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages"), request
    ).success
    assert len(spy.calls) == 1

    # An instrumented registry installed only for this structural test proves
    # rejection happens before Dispatcher reads its own registry.
    instrumented = _LookupCountingMapping({Family.CLAUDE: spy})
    dispatcher._Dispatcher__adapters = instrumented  # type: ignore[attr-defined]
    with pytest.raises(GrantMismatchError):
        dispatcher.invoke(
            grant,
            CallTarget(Family.CLAUDE, Operation.GENERAL, "other", "messages"),
            request,
        )
    assert instrumented.lookups == 0

    public = [name for name in dir(dispatcher) if not name.startswith("_")]
    assert all(
        "adapter" not in name.lower() and "credential" not in name.lower() for name in public
    )


def test_sanctioned_route_fallback_uses_only_the_resolved_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )
    assert grant.routes == (AuthRoute.SANCTIONED_PAID, AuthRoute.SUBSCRIPTION_OAUTH)
    consumed: list[AuthRoute] = []
    original_consume = AuthGrant._consume

    def record_consume(self: AuthGrant, route: AuthRoute):
        consumed.append(route)
        return original_consume(self, route)

    monkeypatch.setattr(AuthGrant, "_consume", record_consume)
    spy = _FailingThenSuccessfulAdapter()
    response = Dispatcher({Family.GEMINI: spy}).invoke(
        grant,
        CallTarget(Family.GEMINI, Operation.GEMINI_DEEP_RESEARCH, "deep-research", "interactions"),
        TurnRequest("prompt", "deep-research"),
    )
    assert response.success
    assert len(spy.calls) == len(grant.routes)
    assert consumed == list(grant.routes)
    assert all(not hasattr(turn, "credential") for turn in spy.calls)
    assert not hasattr(response, "credential")


def test_terminal_timeout_stops_dispatcher_route_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )
    assert len(grant.routes) == 2
    adapter = _TimeoutAdapter()
    response = Dispatcher({Family.GEMINI: adapter}).invoke(
        grant,
        CallTarget(Family.GEMINI, Operation.GEMINI_DEEP_RESEARCH, "deep-research", "interactions"),
        TurnRequest("prompt", "deep-research"),
    )
    assert response.stop_reason is TurnStopReason.TIMEOUT
    assert len(adapter.calls) == 1


def test_interactions_grant_cannot_be_replayed_to_another_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_INTERACTIONS,
        model="pro",
        endpoint="interactions",
        profile="personal-cli",
    )
    spy = _SpyAdapter()
    with pytest.raises(GrantMismatchError):
        Dispatcher({Family.GEMINI: spy}).invoke(
            grant,
            CallTarget(Family.GEMINI, Operation.GEMINI_INTERACTIONS, "pro", "messages"),
            TurnRequest("prompt", "pro"),
        )
    assert not spy.calls


def test_build_dispatcher_skips_a_family_refused_at_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def selectively_refuse(family: Family, *, profile: str | None = None) -> None:
        if family is Family.GEMINI:
            raise AuthConfigError("No route for gemini")

    monkeypatch.setattr("aido.dispatch.check_family_available", selectively_refuse)
    dispatcher = build_dispatcher(profile="personal-cli")
    registered = set(dispatcher._Dispatcher__adapters)

    assert Family.GEMINI not in registered
    assert Family.CLAUDE in registered


def test_dispatcher_reports_the_preflight_refusal_for_an_unregistered_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reason = "No route for gemini"

    def selectively_refuse(family: Family, *, profile: str | None = None) -> None:
        if family is Family.GEMINI:
            raise AuthConfigError(reason)

    monkeypatch.setattr("aido.dispatch.check_family_available", selectively_refuse)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    dispatcher = build_dispatcher(profile="personal-cli")
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )

    with pytest.raises(
        AuthConfigError,
        match=(
            "No adapter registered for family=gemini; "
            "check_family_available refused it at build_dispatcher time: No route for gemini"
        ),
    ):
        dispatcher.invoke(grant, grant.target, TurnRequest("prompt", "deep-research"))


def test_build_dispatcher_logs_refusal_reason_for_skipped_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)

    def selective_refuse(family: Family, *, profile: str | None = None) -> None:
        if family is Family.GEMINI:
            raise AuthConfigError("No Gemini route for family=gemini profile=personal-cli")
        _real_check_family_available(family, profile=profile)

    monkeypatch.setattr("aido.dispatch.check_family_available", selective_refuse)

    events: list[tuple[object, dict[str, object]]] = []

    class _Log:
        def warning(self, event: object, **fields: object) -> None:
            events.append((event, fields))

    monkeypatch.setattr("aido.dispatch.log", _Log())
    dispatcher = build_dispatcher(profile="personal-cli")
    registered = set(dispatcher._Dispatcher__adapters)

    assert Family.GEMINI not in registered
    assert Family.CLAUDE in registered
    assert Family.CODEX in registered
    assert events == [
        (
            "family_not_registered",
            {
                "family": "gemini",
                "reason": "No Gemini route for family=gemini profile=personal-cli",
            },
        )
    ]


@settings(
    max_examples=50, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    family=st.sampled_from(list(Family)),
    operation=st.sampled_from(list(Operation)),
    model=st.sampled_from(["model-a", "model-b"]),
    endpoint=st.sampled_from(["messages", "interactions"]),
    mismatch_kind=st.sampled_from(["family", "operation", "model", "endpoint"]),
)
def test_binding_mismatch_property_matrix(
    monkeypatch: pytest.MonkeyPatch,
    family: Family,
    operation: Operation,
    model: str,
    endpoint: str,
    mismatch_kind: str,
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)
    if operation is Operation.GEMINI_INTERACTIONS or (
        family is Family.GEMINI and operation is Operation.GEMINI_DEEP_RESEARCH
    ):
        endpoint = "interactions"
    try:
        grant = resolve_auth(
            family, operation, model=model, endpoint=endpoint, profile="personal-cli"
        )
    except AuthConfigError:
        return
    target = grant.target
    spy = _SpyAdapter()
    dispatcher = Dispatcher(dict.fromkeys(Family, spy))

    assert dispatcher.invoke(grant, target, TurnRequest("ok", target.model)).success
    calls_before_mismatch = len(spy.calls)
    alternate_family = Family.GEMINI if target.family is not Family.GEMINI else Family.CLAUDE
    alternate_operation = (
        Operation.GENERAL
        if target.operation is not Operation.GENERAL
        else Operation.GEMINI_INTERACTIONS
    )
    alternate_model = "model-b" if target.model == "model-a" else "model-a"
    alternate_endpoint = "interactions" if target.endpoint == "messages" else "messages"
    mismatch = CallTarget(
        alternate_family if mismatch_kind == "family" else target.family,
        alternate_operation if mismatch_kind == "operation" else target.operation,
        alternate_model if mismatch_kind == "model" else target.model,
        alternate_endpoint if mismatch_kind == "endpoint" else target.endpoint,
    )
    with pytest.raises(GrantMismatchError):
        dispatcher.invoke(grant, mismatch, TurnRequest("no", mismatch.model))
    assert len(spy.calls) == calls_before_mismatch
