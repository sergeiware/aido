"""Request-bound provider authorization and subprocess environment hygiene.

Capabilities here are construction-guarded against unsupported ordinary use;
they are not a sandbox against hostile Python executing in this process.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Self

import structlog

from aido.aido_config import METERED_PROFILE
from aido.families import Family
from aido.machine_profile import ProfileName, detect_profile, machine_provisioning_help
from aido.route_labels import normalize_profile_name
from aido.tool_paths import cx_path

log = structlog.get_logger("aido.auth")


class AuthError(RuntimeError):
    """Base authorization error."""


class MeteredBillingHazardError(AuthError):
    """A configuration would send a turn to an unsanctioned metered route."""


class AuthConfigError(AuthError):
    """No authorized route is available for a request."""


class MachineNotProvisionedError(AuthConfigError):
    """No route could be authorized because the machine has no billing classification.

    A subclass of AuthConfigError so existing handlers keep working, and distinct so a
    caller can tell "this machine is not provisioned" from "this machine is provisioned
    and correctly refused this call".
    """


class GrantMismatchError(AuthError):
    """A grant is being replayed for a different call target."""


class AuthRoute(str, Enum):
    SUBSCRIPTION_OAUTH = "subscription_oauth"
    PROVIDER = "provider"
    DIRECT_API = "direct_api"  # direct metered Anthropic API call, authorized by the
    # machine configured metered API profile, not by a provider flag
    SANCTIONED_PAID = "sanctioned_paid"
    GATEWAY_API = "gateway_api"  # Azure OpenAI gateway (OpenAI family), authorized by
    # an explicit AI_PROVIDER_CODEX/CODEX_AUTH_MODE=azure route on a metered API machine.
    # Distinct from PROVIDER (Claude/Foundry) so neither family's credential handle can
    # be reached through the other's route.


class Operation(str, Enum):
    GENERAL = "general"
    GEMINI_INTERACTIONS = "gemini_interactions"
    GEMINI_DEEP_RESEARCH = "gemini_deep_research"


@dataclass(frozen=True, slots=True)
class CallTarget:
    family: Family
    operation: Operation
    model: str
    endpoint: str


@dataclass(frozen=True, slots=True)
class _CredentialHandle:
    """Resolver-private credential reference; never exposed by a grant."""

    route: AuthRoute
    _secret: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class _RoutePlan:
    operation: Operation
    routes: tuple[AuthRoute, ...]
    _handles: Mapping[AuthRoute, _CredentialHandle] = field(repr=False)


_GRANT_MINT = object()
_CLAUDE_PROVIDER_FLAGS: tuple[str, ...] = (
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_FOUNDRY",
)
_TRUTHY = frozenset({"1", "true", "yes", "on", "y"})
_SANCTIONED_OPERATIONS = frozenset({Operation.GEMINI_INTERACTIONS, Operation.GEMINI_DEEP_RESEARCH})


@dataclass(frozen=True, slots=True, init=False)
class AuthGrant:
    """A resolver-produced, request-bound capability.

    It is construction-guarded and non-serializable against unsupported
    ordinary use.  Hostile in-process Python can bypass module privacy, so this
    is intentionally not claimed to be unforgeable.
    """

    target: CallTarget
    _plan: _RoutePlan = field(repr=False)

    def __init__(self, target: CallTarget, plan: _RoutePlan, *, _mint: object = None) -> None:
        if _mint is not _GRANT_MINT:
            raise TypeError("AuthGrant is minted only by resolve_auth")
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "_plan", plan)

    @classmethod
    def _create(cls, target: CallTarget, plan: _RoutePlan) -> Self:  # pragma: no mutate block
        return cls(target, plan, _mint=_GRANT_MINT)

    def __reduce_ex__(self, protocol: int) -> object:  # pragma: no mutate block
        raise TypeError("AuthGrant is process-local and not serializable")

    @property
    def route(self) -> AuthRoute:  # pragma: no mutate block
        return self._plan.routes[0]

    @property
    def routes(self) -> tuple[AuthRoute, ...]:  # pragma: no mutate block
        return self._plan.routes

    def matches(self, target: CallTarget) -> bool:  # pragma: no mutate block
        return self.target == target

    def _consume(self, route: AuthRoute) -> _CredentialHandle:  # pragma: no mutate block
        return self._plan._handles[route]


def _is_truthy(value: str | None) -> bool:  # pragma: no mutate block
    return (value or "").strip().lower() in _TRUTHY


def _foundry_credentials_available() -> bool:  # pragma: no mutate block
    """Return whether the complete Foundry credential pair is present."""
    return bool(
        (
            os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1")
            or os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")
        )
        and os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
    )


def bedrock_provider_enabled() -> bool:
    """Whether ``CLAUDE_CODE_USE_BEDROCK`` authorizes the Bedrock provider route.

    Exposed so backend selection reads the flag through the same truthiness rule the
    resolver applies, rather than re-implementing it and drifting. This answers only
    "is the route authorized" — whether Bedrock is *usable* additionally needs AWS
    credentials (``research.backends.bedrock_configured``).
    """
    return _is_truthy(os.environ.get("CLAUDE_CODE_USE_BEDROCK"))


def _claude_provider_available(profile: ProfileName) -> bool:  # pragma: no mutate block
    """Return whether Claude has an explicitly authorized provider route."""
    return any(_is_truthy(os.environ.get(flag)) for flag in _CLAUDE_PROVIDER_FLAGS) or (
        profile == METERED_PROFILE and _foundry_credentials_available()
    )


def _claude_direct_api_available(profile: ProfileName) -> bool:
    """Whether the machine profile itself authorizes a direct metered Anthropic API call.

    The metered API profile is an explicit opt-in: an exported ANTHROPIC_API_KEY
    there is the sanctioned mechanism, not a hazard (D-10). No other profile reaches this.
    """
    return profile == METERED_PROFILE and bool(os.environ.get("ANTHROPIC_API_KEY"))


def _provisioning_hint(profile: ProfileName) -> str:
    """Return AIDO_MACHINE_ID remediation text for an unclassified machine, or "" otherwise."""
    if profile != "unknown":
        return ""
    return "\n" + machine_provisioning_help()


def _claude_oauth_available() -> bool:  # pragma: no mutate block
    return (
        bool(os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"))
        or shutil.which(os.environ.get("CLAUDE_CLI", "claude")) is not None
    )


def _credit_floor_check_available() -> bool:  # pragma: no mutate block
    """Whether the paid Gemini route may run without crossing the credit floor.

    Delegates to the local spend ledger guard, which fails closed when its config or
    ledger is missing or unreadable.
    """
    from aido import gemini_credit

    return gemini_credit.paid_route_allowed()


def _gemini_subscription_available() -> bool:  # pragma: no mutate block
    return shutil.which(os.environ.get("GEMINI_CLI", "gemini")) is not None


def _codex_subscription_available() -> bool:  # pragma: no mutate block
    # Consistency with what actually gets spawned is now structural rather than
    # a comment asking two files to agree: this probe and codex_cli both call
    # tool_paths.cx_path(). They had already drifted — this probe honoured
    # AIDO_CX_PATH while codex_cli bound ~/.claude/bin/cx at import, so an
    # override made this report Codex available and the spawn go somewhere that
    # does not exist (audit F-04). The shared definition lives in a neutral leaf
    # because auth must not import aido.backends._adapters.
    return cx_path().exists()


def _azure_gateway_route_available(profile: ProfileName) -> bool:
    """Whether an explicitly-configured, credentialed Azure OpenAI gateway route exists.

    THREE independent conditions, all required:

    1. The provider axis explicitly names the gateway (``AI_PROVIDER_CODEX`` /
       ``CODEX_AUTH_MODE``). Credential presence alone is never enough — a personal
       machine that happens to export ``AZURE_OPENAI_API_KEY`` must keep using its
       OAuth subscription, so the route must be *asked for*.
    2. Both credential halves are present (key + base URL).
    3. The machine is assigned the metered API profile. An
       ``unknown`` profile therefore gets no gateway route, preserving the
       fail-closed refusal of every metered route on an unclassified machine.
    """
    from aido.provider_config import CodexProvider, azure_gateway_configured, resolve_codex_provider

    return (
        resolve_codex_provider() is CodexProvider.AZURE
        and azure_gateway_configured()
        and profile == METERED_PROFILE
    )


def _detect_family_hazards(family: Family, profile: ProfileName) -> None:
    """Apply the single family/profile-only hazard policy shared by both APIs.

    Claude carve-out (D-10): a bare ANTHROPIC_API_KEY is a hazard on every profile
    except the metered API profile, where it is the sanctioned DIRECT_API route rather than a hazard to
    refuse. When no route exists and profile == "unknown", raises
    MachineNotProvisionedError instead of the base AuthConfigError, naming AIDO_MACHINE_ID and
    the fix — never silent (D-10 ratified refinement).
    """
    if family is Family.CODEX and os.environ.get("OPENAI_API_KEY"):
        raise MeteredBillingHazardError("OPENAI_API_KEY is forbidden for Codex on every profile")
    if family is Family.CLAUDE:
        if (
            os.environ.get("ANTHROPIC_API_KEY")
            and profile != METERED_PROFILE
            and not any(_is_truthy(os.environ.get(flag)) for flag in _CLAUDE_PROVIDER_FLAGS)
        ):
            raise MeteredBillingHazardError(
                "ANTHROPIC_API_KEY is set with no CLAUDE_CODE_USE_* provider route"
                + _provisioning_hint(profile)
            )
        if _foundry_credentials_available() and profile != METERED_PROFILE:
            raise MeteredBillingHazardError(
                "Foundry credentials are forbidden outside the metered API profile"
                + _provisioning_hint(profile)
            )
        if (
            not _claude_provider_available(profile)
            and not _claude_direct_api_available(profile)
            and not _claude_oauth_available()
        ):
            error_cls = MachineNotProvisionedError if profile == "unknown" else AuthConfigError
            raise error_cls(
                f"No Claude route for family={family.value} profile={profile}"
                + _provisioning_hint(profile)
            )
    elif family is Family.CODEX:
        # The gateway is an alternative to the CLI subscription, not a replacement:
        # a machine with the gateway configured but no `cx` binary can still make
        # OpenAI calls through aido's own transport.
        if not _codex_subscription_available() and not _azure_gateway_route_available(profile):
            error_cls = MachineNotProvisionedError if profile == "unknown" else AuthConfigError
            raise error_cls(
                f"No Codex subscription route for family={family.value} profile={profile}"
                + _provisioning_hint(profile)
            )
    elif family is Family.GEMINI and not (
        _gemini_subscription_available() or os.environ.get("GEMINI_API_KEY")
    ):
        error_cls = MachineNotProvisionedError if profile == "unknown" else AuthConfigError
        raise error_cls(
            f"No Gemini route for family={family.value} profile={profile}"
            + _provisioning_hint(profile)
        )


def check_family_available(
    family: Family, *, profile: ProfileName | None = None
) -> None:  # pragma: no mutate block
    """Run only family/profile hazards; do not mint a request authorization."""
    _detect_family_hazards(family, normalize_profile_name(profile) if profile else detect_profile())


def _routes_for(
    family: Family, operation: Operation, profile: ProfileName, endpoint: str = "messages"
) -> tuple[AuthRoute, ...]:  # pragma: no mutate block
    if family is Family.CLAUDE:
        if profile == "unknown" and _claude_provider_available(profile):
            raise MachineNotProvisionedError(
                f"Refusing metered Claude route on unknown profile={profile}"
                + _provisioning_hint(profile)
            )
        if _claude_provider_available(profile):
            return (AuthRoute.PROVIDER,)
        if _claude_direct_api_available(profile):
            return (AuthRoute.DIRECT_API,)
        if _claude_oauth_available():
            return (AuthRoute.SUBSCRIPTION_OAUTH,)
    elif family is Family.CODEX:
        # Endpoint decides, because the two routes are not interchangeable: the
        # gateway serves the HTTP "responses" endpoint in-process, while the CLI
        # subscription serves "messages" by spawning `cx`. Preferring one globally
        # would either strand the transport or reroute every existing CLI critic.
        if endpoint == "responses":
            if _azure_gateway_route_available(profile):
                return (AuthRoute.GATEWAY_API,)
            raise AuthConfigError(
                f"No Azure OpenAI gateway route for endpoint={endpoint!r}: needs "
                f"AI_PROVIDER_CODEX=azure (or CODEX_AUTH_MODE=azure), both "
                f"AZURE_OPENAI_API_KEY and AZURE_OPENAI_BASE_URL, and a metered API "
                f"machine (profile={profile})." + _provisioning_hint(profile)
            )
        if _codex_subscription_available():
            return (AuthRoute.SUBSCRIPTION_OAUTH,)
    elif family is Family.GEMINI:
        key_set = bool(os.environ.get("GEMINI_API_KEY"))
        paid = key_set and _credit_floor_check_available()
        free = _gemini_subscription_available()
        if key_set and not paid and not free:
            raise AuthConfigError(
                "Refusing the paid Gemini route: the credit floor check is unavailable, "
                "so a call could spend the reserved credit floor." + _provisioning_hint(profile)
            )
        if profile == "unknown" and paid:
            raise MachineNotProvisionedError(
                f"Refusing metered Gemini route on unknown profile={profile}"
                + _provisioning_hint(profile)
            )
        if operation in _SANCTIONED_OPERATIONS and paid:
            if free:
                return (AuthRoute.SANCTIONED_PAID, AuthRoute.SUBSCRIPTION_OAUTH)
            return (AuthRoute.SANCTIONED_PAID,)
        if free:
            return (AuthRoute.SUBSCRIPTION_OAUTH,)
    error_cls = MachineNotProvisionedError if profile == "unknown" else AuthConfigError
    raise error_cls(
        f"No authorized route for family={family.value} profile={profile}"
        + _provisioning_hint(profile)
    )


def _credential_handle(route: AuthRoute) -> _CredentialHandle:  # pragma: no mutate block
    """Snapshot route material inside the resolver-owned route plan."""
    if route is AuthRoute.PROVIDER:
        secret = os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1") or os.environ.get(
            "ANTHROPIC_FOUNDRY_API_KEY"
        )
    elif route is AuthRoute.DIRECT_API:
        secret = os.environ.get("ANTHROPIC_API_KEY")
    elif route is AuthRoute.GATEWAY_API:
        from aido.provider_config import azure_gateway_key

        secret = azure_gateway_key()
    elif route is AuthRoute.SANCTIONED_PAID:
        secret = os.environ.get("GEMINI_API_KEY")
    else:
        secret = None
    return _CredentialHandle(route, secret)


def resolve_auth(
    family: Family,
    operation: Operation = Operation.GENERAL,
    *,
    model: str,
    endpoint: str,
    profile: ProfileName | None = None,
) -> AuthGrant:
    """Resolve one request-bound authorization capability."""
    resolved_profile = normalize_profile_name(profile) if profile else detect_profile()
    _detect_family_hazards(family, resolved_profile)
    if family is not Family.GEMINI and operation in _SANCTIONED_OPERATIONS:
        raise AuthConfigError(
            f"operation={operation.value} is only available for family={Family.GEMINI.value}"
        )
    if (
        family is Family.GEMINI
        and operation in _SANCTIONED_OPERATIONS
        and endpoint != "interactions"
    ):
        raise AuthConfigError(
            f"Gemini operation={operation.value} requires endpoint=interactions, got {endpoint!r}"
        )
    routes = _routes_for(family, operation, resolved_profile, endpoint)
    target = CallTarget(family, operation, model, endpoint)
    plan = _RoutePlan(
        operation,
        routes,
        {route: _credential_handle(route) for route in routes},
    )
    grant = AuthGrant._create(target, plan)
    if AuthRoute.SANCTIONED_PAID in routes:
        log.info("sanctioned_paid_route_resolved", family=family.value, operation=operation.value)
    if AuthRoute.DIRECT_API in routes:
        log.info("direct_api_route_resolved", family=family.value, profile=resolved_profile)
    return grant


def child_env(grant: AuthGrant) -> dict[str, str]:
    """Return the only child-process environment allowed for a grant."""
    env = dict(os.environ)
    if grant.target.family is Family.CLAUDE:
        env.pop("CLAUDECODE", None)
        env.pop("CLAUDE_CODE_ENTRYPOINT", None)
    if grant.target.family is Family.CODEX:
        env.pop("OPENAI_API_KEY", None)
    if grant.target.family is Family.GEMINI:
        # API keys are consumed in-process through resolver-owned handles.  A
        # Gemini CLI child may use its OAuth session, but must never inherit a
        # key that would silently change its billing route.
        env.pop("GEMINI_API_KEY", None)
    return env
