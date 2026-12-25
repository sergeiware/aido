"""TASK-0 — the OpenAI/GPT provider axis: registry, resolver, auth, transport.

Behaviour under test, stated as the acceptance conditions:

AC-1 The metered-spend guard stays armed. ``OPENAI_API_KEY`` is refused for Codex on
     every profile; ``AZURE_OPENAI_API_KEY`` is a distinct name and is permitted.
AC-2 The provider axis fails closed: unset / empty / unrecognized → OAuth.
AC-3 A route is never inferred from ambient credentials — the gateway must be asked
     for explicitly, and an ``unknown`` profile gets no metered route.
AC-4 The registry serves the live-verified models and fails loudly on anything else.
AC-5 The transport is construction-guarded on family AND route, and speaks the
     Responses protocol with an ``api-key`` header.
"""

from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path

import pytest

from aido import route_labels
from aido.aido_config import METERED_PROFILE
from aido.auth import (
    AuthConfigError,
    AuthRoute,
    MeteredBillingHazardError,
    resolve_auth,
)
from aido.families import Family
from aido.model_registry import (
    OPENAI_MODEL_BACKEND_REGISTRY,
    BackendModelMismatchError,
    azure_openai_model_name,
    openai_backends_for_model,
    select_openai_backend,
)
from aido.provider_config import (
    AZURE_OPENAI_ROUTE,
    CodexProvider,
    azure_gateway_base_url,
    azure_gateway_configured,
    azure_gateway_key,
    resolve_codex_provider,
)

_GATEWAY_URL = "https://gateway.example.test/openai/v1"

_PROVIDER_ENV = (
    "AI_PROVIDER_CODEX",
    "CODEX_AUTH_MODE",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_API_KEY_2",
    "AZURE_OPENAI_BASE_URL",
    "OPENAI_API_KEY",
)


@pytest.fixture
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Scrub every var this axis reads, so no ambient value leaks into a case."""
    for key in _PROVIDER_ENV:
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def _configure_gateway(monkeypatch: pytest.MonkeyPatch, *, value: str = "azure") -> None:
    monkeypatch.setenv("AI_PROVIDER_CODEX", value)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-gateway-key")
    monkeypatch.setenv("AZURE_OPENAI_BASE_URL", _GATEWAY_URL)


def _configure_metered_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a recognized metered API profile AIDO_MACHINE_ID for paths that detect the profile themselves.

    ``tests/conftest.py`` scrubs ``AIDO_MACHINE_ID`` so no test inherits the developer's
    machine. The composition root (``make_azure_openai_backend``) resolves auth
    without an explicit ``profile=``, so a case exercising it must state the machine
    it means — and the resulting refusal on an unset host is itself pinned by
    ``test_gateway_route_refused_on_unknown_profile``.
    """
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")


# ---------------------------------------------------------------------------
# AC-1 — the metered-spend guard, both halves
# ---------------------------------------------------------------------------


def test_openai_api_key_still_refused_for_codex_on_every_profile(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-1a: the forbidden name is refused on metered API profile, personal-cli, and unknown.

    This is the half that must NOT be "fixed" into consistency with the gateway
    variable: raw OpenAI spend is unsanctioned everywhere.
    """
    clean_provider_env.setenv("OPENAI_API_KEY", "metered-key")
    for profile in (METERED_PROFILE, "personal-cli", "unknown"):
        with pytest.raises(MeteredBillingHazardError) as error:
            resolve_auth(Family.CODEX, model="codex:review", endpoint="cx", profile=profile)
        assert str(error.value) == "OPENAI_API_KEY is forbidden for Codex on every profile"


def test_openai_api_key_refused_even_when_gateway_fully_configured(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-1a: a sanctioned gateway route does not launder the forbidden variable.

    The guard is exact-name and unconditional, so configuring the gateway must not
    become a way to make ``OPENAI_API_KEY`` acceptable.
    """
    _configure_gateway(clean_provider_env)
    clean_provider_env.setenv("OPENAI_API_KEY", "metered-key")
    with pytest.raises(MeteredBillingHazardError):
        resolve_auth(
            Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile=METERED_PROFILE
        )


def test_gateway_variable_is_permitted_and_yields_a_gateway_route(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-1b: AZURE_OPENAI_API_KEY is a distinct, permitted name — no hazard raised."""
    _configure_gateway(clean_provider_env)
    grant = resolve_auth(
        Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile=METERED_PROFILE
    )
    assert grant.route is AuthRoute.GATEWAY_API


def test_gateway_key_name_is_not_the_forbidden_name() -> None:
    """AC-1: pin the distinctness itself, so a rename cannot silently collapse them."""
    from aido.provider_config import AZURE_GATEWAY_KEY_ENVS

    assert "OPENAI_API_KEY" not in AZURE_GATEWAY_KEY_ENVS


# ---------------------------------------------------------------------------
# AC-2 — fail closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["", "   ", "bedrock", "azure_other", "true", "1", "OAUTH-ish"])
def test_unset_or_unrecognized_provider_resolves_to_oauth(
    clean_provider_env: pytest.MonkeyPatch, raw: str
) -> None:
    """AC-2: every non-gateway value lands on the non-metered default."""
    clean_provider_env.setenv("AI_PROVIDER_CODEX", raw)
    assert resolve_codex_provider() is CodexProvider.OAUTH


def test_absent_provider_var_resolves_to_oauth(clean_provider_env: pytest.MonkeyPatch) -> None:
    """AC-2: absence is the safe default, not an error."""
    assert resolve_codex_provider() is CodexProvider.OAUTH


@pytest.mark.parametrize("var", ["AI_PROVIDER_CODEX", "CODEX_AUTH_MODE"])
@pytest.mark.parametrize(
    "value",
    [
        "azure",
        AZURE_OPENAI_ROUTE,
        "example-legacy-gateway",
        "AZURE",
        " Azure ",
    ],
)
def test_both_env_names_and_spellings_select_the_gateway(
    clean_provider_env: pytest.MonkeyPatch, var: str, value: str
) -> None:
    """AC-2: both environment names accept the canonical and historical spellings."""
    clean_provider_env.setitem(
        route_labels._LEGACY_ROUTE_FINGERPRINTS,
        sha256(b"example-legacy-gateway").hexdigest(),
        AZURE_OPENAI_ROUTE,
    )
    clean_provider_env.setenv(var, value)
    assert resolve_codex_provider() is CodexProvider.AZURE


def test_ai_provider_codex_outranks_codex_auth_mode(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-2: precedence is explicit, so the migration target wins during overlap."""
    clean_provider_env.setenv("AI_PROVIDER_CODEX", "oauth")
    clean_provider_env.setenv("CODEX_AUTH_MODE", "azure")
    assert resolve_codex_provider() is CodexProvider.OAUTH


# ---------------------------------------------------------------------------
# AC-3 — never infer from ambient credentials
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "provider_selected", "gateway_allowed"),
    [
        ("subscription-1.example.test", False, False),
        ("subscription-1.example.test", True, False),
        ("unlisted.example.test", False, False),
        ("unlisted.example.test", True, False),
        ("metered-4.example.test", False, False),
        ("metered-4.example.test", True, True),
    ],
)
def test_billing_gate_requires_both_the_metered_host_and_provider_selection(
    clean_provider_env: pytest.MonkeyPatch,
    tmp_path: Path,
    host: str,
    provider_selected: bool,
    gateway_allowed: bool,
) -> None:
    fake_cx = tmp_path / "cx"
    fake_cx.touch()
    clean_provider_env.setenv("AIDO_CX_PATH", str(fake_cx))
    clean_provider_env.setenv("AIDO_MACHINE_ID", host)
    clean_provider_env.setenv("AZURE_OPENAI_API_KEY", "ambient-key")
    clean_provider_env.setenv("AZURE_OPENAI_BASE_URL", _GATEWAY_URL)
    if provider_selected:
        clean_provider_env.setenv("AI_PROVIDER_CODEX", AZURE_OPENAI_ROUTE)

    subscription = resolve_auth(Family.CODEX, model="codex:review", endpoint="cx")
    assert subscription.route is AuthRoute.SUBSCRIPTION_OAUTH
    if gateway_allowed:
        gateway = resolve_auth(Family.CODEX, model="gpt-5.6-sol", endpoint="responses")
        assert gateway.route is AuthRoute.GATEWAY_API
    else:
        with pytest.raises(AuthConfigError, match="No Azure OpenAI gateway route"):
            resolve_auth(Family.CODEX, model="gpt-5.6-sol", endpoint="responses")


def test_gateway_route_refused_on_unknown_profile(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-3: an unclassified machine gets no metered route, even fully configured."""
    _configure_gateway(clean_provider_env)
    with pytest.raises(AuthConfigError):
        resolve_auth(Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile="unknown")


def test_gateway_route_refused_on_personal_profile(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-3: the gateway is authorized only by the metered API profile."""
    _configure_gateway(clean_provider_env)
    with pytest.raises(AuthConfigError):
        resolve_auth(
            Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile="personal-cli"
        )


def test_responses_endpoint_refused_without_the_provider_selection(
    clean_provider_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AC-3: credentials present, selection absent → refuse, and say what is missing."""
    fake_cx = tmp_path / "cx"
    fake_cx.write_text("")
    clean_provider_env.setenv("AIDO_CX_PATH", str(fake_cx))
    clean_provider_env.setenv("AZURE_OPENAI_API_KEY", "ambient-key")
    clean_provider_env.setenv("AZURE_OPENAI_BASE_URL", _GATEWAY_URL)
    with pytest.raises(AuthConfigError) as error:
        resolve_auth(
            Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile=METERED_PROFILE
        )
    assert "AI_PROVIDER_CODEX" in str(error.value)


def test_half_configured_gateway_is_not_configured(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """AC-3: a key with no URL, or a URL with no key, is not a usable route."""
    clean_provider_env.setenv("AI_PROVIDER_CODEX", "azure")
    clean_provider_env.setenv("AZURE_OPENAI_API_KEY", "key-only")
    assert azure_gateway_configured() is False
    with pytest.raises(AuthConfigError):
        resolve_auth(
            Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile=METERED_PROFILE
        )


def test_numbered_gateway_key_is_the_fallback(clean_provider_env: pytest.MonkeyPatch) -> None:
    """The Foundry _1/_2 precedent: the primary name wins, the sibling is a fallback."""
    clean_provider_env.setenv("AZURE_OPENAI_API_KEY_2", "second-key")
    assert azure_gateway_key() == "second-key"
    clean_provider_env.setenv("AZURE_OPENAI_API_KEY", "first-key")
    assert azure_gateway_key() == "first-key"


def test_base_url_helper_reports_absence_as_none(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    assert azure_gateway_base_url() is None
    clean_provider_env.setenv("AZURE_OPENAI_BASE_URL", _GATEWAY_URL)
    assert azure_gateway_base_url() == _GATEWAY_URL


def test_existing_codex_cli_route_is_unchanged_by_the_new_axis(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI subscription route must be untouched: no reroute, no new refusal."""
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)
    grant = resolve_auth(Family.CODEX, model="codex:review", endpoint="cx", profile="personal-cli")
    assert grant.route is AuthRoute.SUBSCRIPTION_OAUTH


def test_gateway_satisfies_family_availability_without_the_cx_binary(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gateway machine with no `cx` installed still has an OpenAI route."""
    from aido.auth import check_family_available

    _configure_gateway(clean_provider_env)
    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: False)
    check_family_available(Family.CODEX, profile=METERED_PROFILE)


# ---------------------------------------------------------------------------
# AC-4 — the registry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model", ["gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.3-codex", "gpt-5.5"]
)
def test_live_verified_models_route_to_the_gateway(model: str) -> None:
    """AC-4: every model verified returning 200 on 2026-08-04 is registered."""
    assert select_openai_backend(model) == AZURE_OPENAI_ROUTE
    assert openai_backends_for_model(model) == [AZURE_OPENAI_ROUTE]


def test_unregistered_openai_model_fails_loudly() -> None:
    """AC-4: an unknown GPT id must not silently reach a route aido cannot bill."""
    with pytest.raises(BackendModelMismatchError) as error:
        select_openai_backend("gpt-4o-global")
    assert "gpt-4o-global" in str(error.value)


def test_unregistered_model_reports_empty_rather_than_raising() -> None:
    """AC-4: the lookup helper mirrors the Claude axis's non-raising contract."""
    assert openai_backends_for_model("gpt-4o-global") == []


def test_the_two_family_registries_share_no_model_ids() -> None:
    """AC-4: separateness is the invariant that keeps cross-axis matches impossible."""
    from aido.model_registry import MODEL_BACKEND_REGISTRY

    assert not set(MODEL_BACKEND_REGISTRY) & set(OPENAI_MODEL_BACKEND_REGISTRY)


def test_deployment_name_translation_is_identity_until_mapped() -> None:
    """AC-4: the gateway serves canonical ids today, so translation is a no-op."""
    assert azure_openai_model_name("gpt-5.6-sol") == "gpt-5.6-sol"


def test_deployment_translation_applies_a_configured_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-4: the map is a real chokepoint, not decoration — prove it translates."""
    monkeypatch.setattr(
        "aido.model_registry.AZURE_OPENAI_MODEL_NAMES", {"gpt-5.6-sol": "sol-deployment"}
    )
    assert azure_openai_model_name("gpt-5.6-sol") == "sol-deployment"


# ---------------------------------------------------------------------------
# AC-5 — the transport
# ---------------------------------------------------------------------------


def test_transport_rejects_a_claude_grant(clean_provider_env: pytest.MonkeyPatch) -> None:
    """AC-5: construction is guarded on family, like _APIBackend/_VertexBackend."""
    from aido.research.openai_backend import AzureOpenAIGatewayBackend

    clean_provider_env.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    claude_grant = resolve_auth(
        Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
    )
    with pytest.raises(TypeError):
        AzureOpenAIGatewayBackend(claude_grant)


def test_transport_rejects_a_codex_subscription_grant(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-5: right family, wrong route — an OAuth grant carries no gateway key."""
    from aido.research.openai_backend import AzureOpenAIGatewayBackend

    monkeypatch.setattr("aido.auth._codex_subscription_available", lambda: True)
    oauth_grant = resolve_auth(
        Family.CODEX, model="codex:review", endpoint="cx", profile="personal-cli"
    )
    with pytest.raises(TypeError):
        AzureOpenAIGatewayBackend(oauth_grant)


def test_transport_rejects_a_non_grant_object() -> None:
    """AC-5: a hand-rolled stand-in cannot substitute for a resolver-minted grant."""
    from aido.research.openai_backend import AzureOpenAIGatewayBackend

    with pytest.raises(TypeError):
        AzureOpenAIGatewayBackend(object())


def test_transport_posts_responses_shape_with_api_key_header(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-5: the wire contract — api-key header (never Bearer), input/output_text.

    Mocks at the HTTP boundary only, so the assertions are about what aido actually
    sends rather than about how it is structured internally.
    """
    from aido.research import openai_backend as module

    _configure_gateway(clean_provider_env)
    _configure_metered_machine(clean_provider_env)
    captured: dict = {}

    class _Response:
        status_code = 200
        text = ""

        @staticmethod
        def json() -> dict:
            return {
                "model": "gpt-5.6-sol",
                "output": [{"content": [{"type": "output_text", "text": "OK"}]}],
                "usage": {"input_tokens": 7, "output_tokens": 1},
            }

    def _fake_post(url: str, **kwargs) -> _Response:
        captured["url"] = url
        captured["headers"] = kwargs["headers"]
        captured["json"] = kwargs["json"]
        return _Response()

    monkeypatch.setattr(module, "RESPONSES_PATH", "/openai/v1/responses")
    import httpx

    monkeypatch.setattr(httpx, "post", _fake_post)

    backend = module.make_azure_openai_backend("gpt-5.6-sol")
    result = backend.create(model="gpt-5.6-sol", input="Say OK", max_output_tokens=16)

    assert result.text == "OK"
    assert result.usage == {"input_tokens": 7, "output_tokens": 1}
    assert captured["url"] == f"{_GATEWAY_URL}/openai/v1/responses"
    assert captured["headers"]["api-key"] == "test-gateway-key"
    assert "Authorization" not in captured["headers"]
    assert captured["json"]["input"] == "Say OK"
    assert captured["json"]["model"] == "gpt-5.6-sol"


def test_transport_raises_with_status_and_body_on_error(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-5: a 403 must be diagnosable, and must not leak the credential."""
    from aido.research import openai_backend as module

    _configure_gateway(clean_provider_env)
    _configure_metered_machine(clean_provider_env)

    class _Response:
        status_code = 403
        text = json.dumps({"error": "list operation is disabled"})

    import httpx

    monkeypatch.setattr(httpx, "post", lambda url, **kwargs: _Response())

    backend = module.make_azure_openai_backend("gpt-5.6-sol")
    with pytest.raises(module.OpenAIGatewayError) as error:
        backend.create(model="gpt-5.6-sol", input="Say OK")
    message = str(error.value)
    assert "403" in message
    assert "list operation is disabled" in message
    assert "test-gateway-key" not in message


def test_composition_root_rejects_an_unregistered_model_before_the_network(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-4+5: registry check precedes auth and transport — no call is attempted."""
    from aido.research import openai_backend as module

    _configure_gateway(clean_provider_env)
    _configure_metered_machine(clean_provider_env)

    def _explode(*args, **kwargs):  # pragma: no cover — must never run
        raise AssertionError("no HTTP call may be made for an unregistered model")

    import httpx

    monkeypatch.setattr(httpx, "post", _explode)
    with pytest.raises(BackendModelMismatchError):
        module.make_azure_openai_backend("gpt-4o-global")


def test_transport_requires_a_base_url(
    clean_provider_env: pytest.MonkeyPatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-5: no silent default host — a missing URL is a loud construction failure."""
    from aido.research.openai_backend import AzureOpenAIGatewayBackend

    _configure_gateway(clean_provider_env)
    grant = resolve_auth(
        Family.CODEX, model="gpt-5.6-sol", endpoint="responses", profile=METERED_PROFILE
    )
    monkeypatch.delenv("AZURE_OPENAI_BASE_URL")
    with pytest.raises(ValueError, match="base URL"):
        AzureOpenAIGatewayBackend(grant)


def test_extract_text_prefers_output_text_and_falls_back_to_blocks() -> None:
    """AC-5: both payload shapes yield text, so an empty string means a real refusal."""
    from aido.research.openai_backend import _extract_text

    assert _extract_text({"output_text": "direct"}) == "direct"
    assert (
        _extract_text(
            {"output": [{"content": [{"type": "output_text", "text": "a"}, {"type": "x"}]}]}
        )
        == "a"
    )
    assert _extract_text({}) == ""


# ---------------------------------------------------------------------------
# The validate-backends consumer
# ---------------------------------------------------------------------------


def test_validate_backends_reports_gateway_only_when_selected_and_credentialed(
    clean_provider_env: pytest.MonkeyPatch,
) -> None:
    """The command must agree with the resolver, not merely with credential presence."""
    from aido.cmd_validate_backends import _all_backends, backend_configured

    assert AZURE_OPENAI_ROUTE in _all_backends()
    assert backend_configured(AZURE_OPENAI_ROUTE) is False

    clean_provider_env.setenv("AZURE_OPENAI_API_KEY", "ambient-key")
    clean_provider_env.setenv("AZURE_OPENAI_BASE_URL", _GATEWAY_URL)
    assert backend_configured(AZURE_OPENAI_ROUTE) is False, "credentials alone must not count"

    clean_provider_env.setenv("AI_PROVIDER_CODEX", "azure")
    assert backend_configured(AZURE_OPENAI_ROUTE) is True


def test_registry_matrix_lists_both_families(capsys: pytest.CaptureFixture[str]) -> None:
    """The offline report surfaces the new axis, so drift is visible without --live."""
    from aido.cmd_validate_backends import _all_backends, _print_registry_matrix

    _print_registry_matrix(_all_backends())
    out = capsys.readouterr().out
    assert "gpt-5.6-sol" in out
    assert "claude-opus-4-7" in out


# ---------------------------------------------------------------------------
# Live gateway calls — opt-in, skipped by default
# ---------------------------------------------------------------------------

_LIVE_ENV = "AIDO_LIVE_AZURE_OPENAI"

live_gateway = pytest.mark.skipif(
    os.environ.get(_LIVE_ENV, "").strip().lower() not in {"1", "true", "yes", "on"},
    reason=f"set {_LIVE_ENV}=1 to make real Azure gateway calls",
)


@live_gateway
@pytest.mark.parametrize("model", ["gpt-5.6-sol", "gpt-5.3-codex"])
def test_live_gateway_call_returns_text(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real call through aido's own transport. Requires the gateway env to be set.

    Opt-in because it spends (a few tokens) and needs network access. Prompts
    are deliberately trivial. Asserts on non-empty text rather than an exact string:
    the contract under test is that aido's routing reaches a live model, not that a
    given model is deterministic.

    ``AIDO_MACHINE_ID`` is re-set because ``tests/conftest.py`` scrubs it for hermeticity, so
    the profile would otherwise be ``unknown`` and the route correctly refused — the
    scrub is right, and this case has to state the machine it means.
    """
    from aido.research.openai_backend import make_azure_openai_backend

    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
    response = make_azure_openai_backend(model).create(
        model=model, input="Reply with exactly: OK", max_output_tokens=2000
    )
    assert response.text.strip()


@live_gateway
def test_live_catalog_is_a_vendor_keyed_dict() -> None:
    """The catalog shape aido's registry comments are derived from.

    ``models`` is a dict keyed by VENDOR, each value a list of deployment entries —
    not a flat list. Pinned because misreading it produced a wrong model inventory
    twice. Unauthenticated, so this needs only network position.
    """
    import httpx

    from aido.provider_config import azure_gateway_base_url

    base = azure_gateway_base_url()
    assert base, f"{_LIVE_ENV} is set but AZURE_OPENAI_BASE_URL is not"
    payload = httpx.get(f"{base.rstrip('/')}/info/models", timeout=30).json()
    assert isinstance(payload["models"], dict)
    assert isinstance(payload["models"]["OpenAI"], list)
    deployments = {e["deployment_name"] for e in payload["models"]["OpenAI"]}
    assert set(OPENAI_MODEL_BACKEND_REGISTRY) <= deployments, (
        "a registered model is no longer in the gateway catalog"
    )


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
