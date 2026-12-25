"""The sole provider-dispatch seam for billable model calls."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol, Self

import structlog

from aido.auth import (
    AuthConfigError,
    AuthError,
    AuthGrant,
    AuthRoute,
    CallTarget,
    GrantMismatchError,
    Operation,
    check_family_available,
    child_env,
)
from aido.backends.turn import (
    TurnRequest,
    TurnResponse,
    TurnStopReason,
    deadline_expired,
    remaining_timeout_s,
    timeout_response,
)
from aido.families import Family
from aido.machine_profile import ProfileName

log = structlog.get_logger("aido.dispatch")

_TURN_MINT = object()


@dataclass(frozen=True, slots=True, init=False)
class AuthorizedTurn:
    """A dispatch-minted turn, construction-guarded for ordinary callers.

    This is not unforgeable against hostile Python in the same process; private
    names and object allocation are not a security boundary in Python.
    """

    target: CallTarget
    request: TurnRequest
    _route: AuthRoute
    _child_env: Mapping[str, str]
    _gemini_api_fallback: Callable[[], TurnResponse] | None

    def __init__(
        self,
        target: CallTarget,
        request: TurnRequest,
        route: AuthRoute,
        child_environment: Mapping[str, str],
        gemini_api_fallback: Callable[[], TurnResponse] | None,
        *,
        _mint: object = None,
    ) -> None:
        if _mint is not _TURN_MINT:
            raise TypeError("AuthorizedTurn is minted only by Dispatcher.invoke")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "request", request)
        object.__setattr__(self, "_route", route)
        object.__setattr__(self, "_child_env", MappingProxyType(dict(child_environment)))
        object.__setattr__(self, "_gemini_api_fallback", gemini_api_fallback)

    @classmethod
    def _create(
        cls,
        target: CallTarget,
        request: TurnRequest,
        route: AuthRoute,
        child_environment: Mapping[str, str],
        gemini_api_fallback: Callable[[], TurnResponse] | None,
    ) -> Self:  # pragma: no mutate block
        return cls(
            target,
            request,
            route,
            child_environment,
            gemini_api_fallback,
            _mint=_TURN_MINT,
        )

    def __reduce_ex__(self, protocol: int) -> object:  # pragma: no mutate block
        raise TypeError("AuthorizedTurn is process-local and not serializable")


class _TurnAdapter(Protocol):
    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse: ...


_REGISTERED_ADAPTER_FAMILIES = (Family.CLAUDE, Family.GEMINI, Family.CODEX)


class AuthorizedInvoke(Protocol):
    def __call__(self, target: CallTarget, request: TurnRequest) -> TurnResponse: ...


class Dispatcher:
    """Validate a grant before adapter selection and invoke the selected adapter."""

    def __init__(
        self,
        adapters: Mapping[Family, _TurnAdapter],
        *,
        refusal_reasons: Mapping[Family, str] | None = None,
    ) -> None:  # pragma: no mutate block
        self.__adapters = MappingProxyType(dict(adapters))
        self.__refusal_reasons = MappingProxyType(dict(refusal_reasons or {}))

    def invoke(self, grant: AuthGrant, target: CallTarget, request: TurnRequest) -> TurnResponse:
        if (
            not grant.matches(target)
            or target.model != request.model
            or (
                target.operation is Operation.GEMINI_INTERACTIONS
                and target.endpoint != "interactions"
            )
        ):
            raise GrantMismatchError("grant does not authorize this call target")
        if target.family not in self.__adapters:
            reason = self.__refusal_reasons.get(target.family)
            message = (
                f"No adapter registered for family={target.family.value}; "
                "check_family_available refused it at build_dispatcher time"
            )
            if reason:
                message += f": {reason}"
            raise AuthConfigError(message)
        adapter = self.__adapters[target.family]
        for route in grant.routes:
            if deadline_expired(request):
                return timeout_response(request, target.family, "dispatcher")
            # Deliberately consumed only after binding validation and only inside
            # the dispatch path; adapters receive no credential-bearing value.
            credential = grant._consume(route)
            turn = AuthorizedTurn._create(
                target,
                request,
                route,
                child_env(grant),
                _gemini_api_fallback(credential, target, request, route),
            )
            response = adapter._invoke(turn)
            if deadline_expired(request):
                return timeout_response(request, target.family, "dispatcher", response)
            if response.success or response.stop_reason == TurnStopReason.TIMEOUT:
                return response
        # AuthGrant is minted only from a non-empty resolver route plan.
        return response


def _gemini_api_fallback(
    credential: object,
    target: CallTarget,
    request: TurnRequest,
    route: AuthRoute,
) -> Callable[[], TurnResponse] | None:
    """Bind a resolver-owned Gemini key without exposing it to an adapter."""
    if target.family is not Family.GEMINI:
        return None
    if route is not AuthRoute.SANCTIONED_PAID:
        return None

    def invoke() -> TurnResponse:
        from aido.gemini.client import _run_deep_research, _try_api_tier

        api_key = getattr(credential, "_secret", None)
        if deadline_expired(request):
            return timeout_response(request, Family.GEMINI, "gemini-api")
        timeout_s = remaining_timeout_s(request)
        if target.operation is Operation.GEMINI_DEEP_RESEARCH:
            result = _run_deep_research(
                request.prompt,
                timeout_s=timeout_s,
                api_key=api_key,
            )
        else:
            result = _try_api_tier(
                request.prompt,
                request.model,
                timeout_s,
                3,
                api_key=api_key,
            )
        if result.success:
            from aido import gemini_credit

            gemini_credit.record_call(
                model=result.model or request.model,
                deep_research=target.operation is Operation.GEMINI_DEEP_RESEARCH,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )
        usage = None
        if result.input_tokens is not None or result.output_tokens is not None:
            usage = {
                "input_tokens": result.input_tokens or 0,
                "output_tokens": result.output_tokens or 0,
                "total_tokens": result.total_tokens or 0,
            }
        response = TurnResponse(
            result.content,
            result.model or request.model,
            Family.GEMINI,
            "gemini-api",
            result.success,
            result.error or None,
            usage,
        )
        if deadline_expired(request):
            return timeout_response(request, Family.GEMINI, "gemini-api", response)
        return response

    return invoke


def build_dispatcher(
    *, profile: ProfileName | None = None
) -> Dispatcher:  # pragma: no mutate block
    """Construct the production registry and its private CLI adapters."""
    # This is intentionally the sole production import site for concrete adapters.
    # Importing an adapter elsewhere would create another path around Dispatcher.
    from aido.backends._adapters.claude_cli import _ClaudeCLIBackend
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend

    factories: Mapping[Family, Callable[[], _TurnAdapter]] = {
        Family.CLAUDE: _ClaudeCLIBackend,
        Family.GEMINI: _GeminiCLIBackend,
        Family.CODEX: _CodexCLIBackend,
    }
    adapters: dict[Family, _TurnAdapter] = {}
    refusal_reasons: dict[Family, str] = {}
    for family in _REGISTERED_ADAPTER_FAMILIES:
        factory = factories[family]
        try:
            check_family_available(family, profile=profile)
        except AuthError as exc:
            # Phase 1's registry contract is intentionally fail-closed per
            # family: no adapter is exposed if its preflight is refused.
            log.warning("family_not_registered", family=family.value, reason=str(exc))
            refusal_reasons[family] = str(exc)
            continue
        adapters[family] = factory()
    return Dispatcher(adapters, refusal_reasons=refusal_reasons)


def build_authorized_invoke(
    dispatcher: Dispatcher, *, profile: ProfileName | None = None
) -> AuthorizedInvoke:  # pragma: no mutate block
    """Return a named closure that resolves a fresh grant for each turn."""
    from aido.auth import resolve_auth

    def authorized_invoke(target: CallTarget, request: TurnRequest) -> TurnResponse:
        grant = resolve_auth(
            target.family,
            target.operation,
            model=target.model,
            endpoint=target.endpoint,
            profile=profile,
        )
        return dispatcher.invoke(grant, target, request)

    return authorized_invoke
