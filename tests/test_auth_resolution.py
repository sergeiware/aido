"""Regression coverage for request-bound provider authorization."""

from __future__ import annotations

import pickle

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aido import auth
from aido.aido_config import METERED_PROFILE, load_machine_profiles
from aido.auth import (
    AuthConfigError,
    AuthGrant,
    AuthRoute,
    CallTarget,
    MachineNotProvisionedError,
    MeteredBillingHazardError,
    Operation,
    check_family_available,
    child_env,
    resolve_auth,
)
from aido.families import Family


def _clear_auth_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "ANTHROPIC_FOUNDRY_API_KEY_1",
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_FOUNDRY_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_claude_personal_cli_uses_subscription(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: "/bin/claude")
    grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    assert grant.route is AuthRoute.SUBSCRIPTION_OAUTH


def test_claude_provider_truthy_and_bare_key_hazard(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "yes")
    grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.PROVIDER
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    with pytest.raises(MeteredBillingHazardError) as error:
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    assert str(error.value) == "ANTHROPIC_API_KEY is set with no CLAUDE_CODE_USE_* provider route"


def test_claude_explicit_provider_allows_anthropic_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.PROVIDER


def test_codex_key_is_always_hazard_and_child_env_scrubs(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(MeteredBillingHazardError) as error:
        resolve_auth(Family.CODEX, model="codex:review", endpoint="cx", profile=METERED_PROFILE)
    assert str(error.value) == "OPENAI_API_KEY is forbidden for Codex on every profile"
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)
    grant = resolve_auth(Family.CODEX, model="codex:review", endpoint="cx", profile="personal-cli")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert "OPENAI_API_KEY" not in child_env(grant)


def test_gemini_paid_is_only_sanctioned_and_plan_is_ordered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    check_family_available(Family.GEMINI, profile="personal-cli")
    with pytest.raises(AuthConfigError) as error:
        resolve_auth(Family.GEMINI, model="pro", endpoint="generate", profile="personal-cli")
    assert str(error.value) == "No authorized route for family=gemini profile=personal-cli"
    paid_only_grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )
    assert paid_only_grant.routes == (AuthRoute.SANCTIONED_PAID,)
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    events: list[tuple[object, dict[str, object]]] = []

    class _Log:
        def info(self, event: object, **fields: object) -> None:
            events.append((event, fields))

    monkeypatch.setattr("aido.auth.log", _Log())
    credential_routes: list[AuthRoute] = []
    original_credential_handle = auth._credential_handle

    def record_credential_route(route: AuthRoute):
        credential_routes.append(route)
        return original_credential_handle(route)

    monkeypatch.setattr("aido.auth._credential_handle", record_credential_route)
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_DEEP_RESEARCH,
        model="deep-research",
        endpoint="interactions",
        profile="personal-cli",
    )
    assert grant.routes == (AuthRoute.SANCTIONED_PAID, AuthRoute.SUBSCRIPTION_OAUTH)
    assert grant.route is grant.routes[0]
    assert not hasattr(grant, "credential")
    assert "paid-key" not in repr(grant)
    assert grant._plan.operation is Operation.GEMINI_DEEP_RESEARCH
    assert credential_routes == [AuthRoute.SANCTIONED_PAID, AuthRoute.SUBSCRIPTION_OAUTH]
    assert events == [
        (
            "sanctioned_paid_route_resolved",
            {"family": "gemini", "operation": "gemini_deep_research"},
        )
    ]


def test_metered_api_bare_key_is_the_sanctioned_direct_api_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    events: list[tuple[object, dict[str, object]]] = []

    class _Log:
        def info(self, event: object, **fields: object) -> None:
            events.append((event, fields))

    monkeypatch.setattr("aido.auth.log", _Log())
    grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.DIRECT_API
    assert ("direct_api_route_resolved", {"family": "claude", "profile": METERED_PROFILE}) in events


def test_metered_api_without_credentials_still_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    with pytest.raises(AuthConfigError, match=f"family=claude profile={METERED_PROFILE}"):
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE)


def test_personal_cli_and_unknown_bare_key_still_raise_metered_hazard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for profile in ("personal-cli", "unknown"):
        with pytest.raises(MeteredBillingHazardError):
            resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile=profile)


def test_provider_route_beats_direct_api_on_metered(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.PROVIDER


def test_unknown_machine_refusal_names_aido_machine_id_and_recognized_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    with pytest.raises(MachineNotProvisionedError) as error:
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="unknown")
    message = str(error.value)
    assert "AIDO_MACHINE_ID" in message
    assert "machine_profiles" in message
    for value in sorted(host for hosts in load_machine_profiles().values() for host in hosts):
        assert value in message


def test_classified_machine_refusal_omits_provisioning_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    with pytest.raises(AuthConfigError) as error:
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    assert "AIDO_MACHINE_ID" not in str(error.value)


def test_grants_are_guarded_frozen_and_nonserializable(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: "/bin/claude")
    target = CallTarget(Family.CLAUDE, Operation.GENERAL, "sonnet", "messages")
    with pytest.raises(TypeError):
        AuthGrant(target, object())  # type: ignore[arg-type]
    grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    with pytest.raises((AttributeError, TypeError)):
        grant.target = target  # type: ignore[misc]
    with pytest.raises(TypeError):
        pickle.dumps(grant)


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "y"])
@pytest.mark.parametrize(
    "flag",
    ["CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_FOUNDRY"],
)
def test_every_claude_provider_truthy_value_is_authorized(
    monkeypatch: pytest.MonkeyPatch, flag: str, value: str
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv(flag, value)
    grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.PROVIDER


def test_claude_cli_override_is_a_subscription_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    _clear_auth_env(monkeypatch)
    cli = tmp_path / "custom-claude"
    cli.write_text("#!/bin/sh\n")
    cli.chmod(0o755)
    monkeypatch.setenv("CLAUDE_CLI", str(cli))
    grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    assert grant.route is AuthRoute.SUBSCRIPTION_OAUTH


def test_auth_config_error_names_family_and_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CLI", "/not/a/claude")
    with pytest.raises(AuthConfigError, match="family=claude profile=personal-cli"):
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")


def test_family_preflight_checks_every_claude_profile_hazard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    with pytest.raises(AuthConfigError) as no_route:
        check_family_available(Family.CLAUDE, profile="personal-cli")
    assert str(no_route.value) == "No Claude route for family=claude profile=personal-cli"

    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "foundry")
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://foundry.example")
    grant = resolve_auth(Family.CLAUDE, model="haiku", endpoint="messages", profile=METERED_PROFILE)
    assert grant.route is AuthRoute.PROVIDER


def test_family_preflight_errors_are_specific_for_codex_and_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: False)
    with pytest.raises(AuthConfigError) as codex_error:
        check_family_available(Family.CODEX, profile="personal-cli")
    assert (
        str(codex_error.value)
        == "No Codex subscription route for family=codex profile=personal-cli"
    )

    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    with pytest.raises(AuthConfigError) as gemini_error:
        check_family_available(Family.GEMINI, profile="personal-cli")
    assert str(gemini_error.value) == "No Gemini route for family=gemini profile=personal-cli"


def test_gemini_operation_binding_rejects_wrong_family_or_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    with pytest.raises(AuthConfigError) as family_error:
        resolve_auth(
            Family.CLAUDE,
            Operation.GEMINI_INTERACTIONS,
            model="sonnet",
            endpoint="interactions",
            profile="personal-cli",
        )
    assert (
        str(family_error.value)
        == "operation=gemini_interactions is only available for family=gemini"
    )

    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    with pytest.raises(AuthConfigError) as endpoint_error:
        resolve_auth(
            Family.GEMINI,
            Operation.GEMINI_INTERACTIONS,
            model="pro",
            endpoint="messages",
            profile="personal-cli",
        )
    assert "requires endpoint=interactions" in str(endpoint_error.value)


@pytest.mark.parametrize("profile", ["unknown", "unlisted-profile"])
def test_unknown_profile_is_subscription_only(
    monkeypatch: pytest.MonkeyPatch, profile: str
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    with pytest.raises(AuthConfigError, match="unknown"):
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile=profile)

    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    with pytest.raises(AuthConfigError, match="unknown"):
        resolve_auth(
            Family.GEMINI,
            Operation.GEMINI_INTERACTIONS,
            model="pro",
            endpoint="interactions",
            profile=profile,
        )


def test_check_family_available_is_non_authorizing(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: None)
    assert check_family_available(Family.GEMINI, profile="personal-cli") is None
    with pytest.raises(AuthConfigError):
        resolve_auth(Family.GEMINI, model="pro", endpoint="messages", profile="personal-cli")


def test_resolver_and_preflight_share_one_hazard_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    calls: list[tuple[Family, str]] = []

    def detect(family: Family, profile: str) -> None:
        calls.append((family, profile))

    monkeypatch.setattr("aido.auth._detect_family_hazards", detect)
    # This test is about the shared hazard detector, not route availability — give Gemini
    # a subscription route explicitly rather than depending on a `gemini` binary being on
    # the developer's PATH (absent on hosts configured for API-only operation, where resolve_auth would raise instead).
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    check_family_available(Family.GEMINI, profile="personal-cli")
    resolve_auth(Family.GEMINI, model="pro", endpoint="messages", profile="personal-cli")
    assert calls == [(Family.GEMINI, "personal-cli"), (Family.GEMINI, "personal-cli")]


def test_child_env_strips_claude_nested_process_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    monkeypatch.setenv("CLAUDECODE", "nested")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "nested")
    grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    env = child_env(grant)
    assert "CLAUDECODE" not in env
    assert "CLAUDE_CODE_ENTRYPOINT" not in env


def test_child_env_strips_gemini_api_keys_from_cli_children(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: True)
    grant = resolve_auth(Family.GEMINI, model="flash", endpoint="messages", profile="personal-cli")
    env = child_env(grant)
    assert "GEMINI_API_KEY" not in env


def test_child_env_tolerates_absent_scrubbed_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.delenv("CLAUDECODE", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_ENTRYPOINT", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("aido.auth.shutil.which", lambda _: "/bin/claude")
    claude_grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli"
    )
    assert child_env(claude_grant)

    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)
    codex_grant = resolve_auth(
        Family.CODEX, model="codex:review", endpoint="cx", profile="personal-cli"
    )
    assert child_env(codex_grant)


def test_machine_signatures_are_authoritative(monkeypatch: pytest.MonkeyPatch) -> None:
    from aido.machine_profile import detect_profile

    for host, expected in {
        "subscription-4.example.test": "personal-cli",
        "metered-3.example.test": METERED_PROFILE,
        "metered-4.example.test": METERED_PROFILE,
        "subscription-1.example.test": "personal-cli",
        "host-a": "personal-cli",
        "metered-1.example.test": METERED_PROFILE,
    }.items():
        monkeypatch.setenv("AIDO_MACHINE_ID", host)
        assert detect_profile() == expected


@pytest.mark.parametrize("gemini", [False, True])
@pytest.mark.parametrize("credential", ["bare", "provider", "none"])
@pytest.mark.parametrize("host", ["unrecognized-host", None])
def test_unknown_machine_never_uses_credentials_to_classify(
    monkeypatch: pytest.MonkeyPatch, host: str | None, gemini: bool, credential: str
) -> None:
    from aido.machine_profile import detect_profile

    _clear_auth_env(monkeypatch)
    if host is None:
        monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    else:
        monkeypatch.setenv("AIDO_MACHINE_ID", host)
    monkeypatch.setattr(
        "aido.machine_profile.shutil.which", lambda _: "/bin/gemini" if gemini else None
    )
    if credential == "bare":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "metered")
    elif credential == "provider":
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    assert detect_profile() == "unknown"


_FAMILIES = st.sampled_from(list(Family))
_OPERATIONS = st.sampled_from(list(Operation))
_MODELS = st.sampled_from(["model-a", "model-b"])
_ENDPOINTS = st.sampled_from(["messages", "interactions"])


@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(
    family=_FAMILIES,
    operation=_OPERATIONS,
    model=_MODELS,
    profile=st.sampled_from(["personal-cli", METERED_PROFILE, "unknown"]),
    claude_oauth=st.booleans(),
    claude_provider=st.booleans(),
    paid=st.booleans(),
    free=st.booleans(),
    codex_subscription=st.booleans(),
    openai_key=st.booleans(),
    anthropic_key=st.booleans(),
)
def test_route_plan_property_matrix(
    monkeypatch: pytest.MonkeyPatch,
    family: Family,
    operation: Operation,
    model: str,
    profile: str,
    claude_oauth: bool,
    claude_provider: bool,
    paid: bool,
    free: bool,
    codex_subscription: bool,
    openai_key: bool,
    anthropic_key: bool,
) -> None:
    _clear_auth_env(monkeypatch)
    if claude_oauth:
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth")
    if claude_provider:
        monkeypatch.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    if paid:
        monkeypatch.setenv("GEMINI_API_KEY", "paid")
    if openai_key:
        monkeypatch.setenv("OPENAI_API_KEY", "metered")
    if anthropic_key:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "metered")
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: codex_subscription)
    # `free` must fully determine the Gemini subscription route, exactly as
    # `codex_subscription` does above. _gemini_subscription_available() probes for a
    # `gemini` binary on PATH, so on a machine with the CLI installed the route appears
    # available even when free=False, and on one without it (an API-only host) the
    # SANCTIONED_PAID+SUBSCRIPTION_OAUTH pair collapses to SANCTIONED_PAID alone and the
    # assertion below fails. Pin the probe so the case under test is the one the
    # parameters describe.
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: free)
    endpoint = (
        "interactions"
        if family is Family.GEMINI
        and operation in {Operation.GEMINI_INTERACTIONS, Operation.GEMINI_DEEP_RESEARCH}
        else "messages"
    )

    try:
        grant = resolve_auth(family, operation, model=model, endpoint=endpoint, profile=profile)
    except (AuthConfigError, MeteredBillingHazardError):
        return
    assert grant.routes
    if AuthRoute.SANCTIONED_PAID in grant.routes:
        assert family is Family.GEMINI
        assert operation in {Operation.GEMINI_INTERACTIONS, Operation.GEMINI_DEEP_RESEARCH}
        # The paid route only carries an OAuth fallback when a subscription route exists
        # to fall back to (_routes_for returns the pair when `free`, else paid alone).
        # Asserting the pair unconditionally only held while an ambient `gemini` binary
        # made `free` effectively always true.
        expected = (
            (AuthRoute.SANCTIONED_PAID, AuthRoute.SUBSCRIPTION_OAUTH)
            if free
            else (AuthRoute.SANCTIONED_PAID,)
        )
        assert grant.routes == expected
    if AuthRoute.DIRECT_API in grant.routes:
        assert family is Family.CLAUDE
        assert profile == METERED_PROFILE
    assert not hasattr(grant, "credential")


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""


def test_paid_gemini_route_refuses_while_the_credit_floor_check_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_auth_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "paid-key")
    monkeypatch.setattr("aido.auth._gemini_subscription_available", lambda: False)
    monkeypatch.setattr("aido.auth._credit_floor_check_available", lambda: False)
    with pytest.raises(AuthConfigError, match="credit floor check is unavailable"):
        resolve_auth(
            Family.GEMINI,
            Operation.GEMINI_DEEP_RESEARCH,
            model="deep-research",
            endpoint="interactions",
            profile="personal-cli",
        )


def test_the_shipped_credit_floor_check_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.undo()
    assert auth._credit_floor_check_available() is False
