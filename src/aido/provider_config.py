"""Resolve provider routing independently of credential presence."""

from __future__ import annotations

import os
from enum import Enum

import structlog

from aido.route_labels import AZURE_OPENAI_ROUTE as AZURE_OPENAI_ROUTE
from aido.route_labels import METERED_API_ROUTE as METERED_API_ROUTE
from aido.route_labels import SUBSCRIPTION_PROFILE as SUBSCRIPTION_PROFILE
from aido.route_labels import ProfileName as ProfileName
from aido.route_labels import normalize_route_label as normalize_route_label

log = structlog.get_logger("aido.provider_config")


class CodexProvider(str, Enum):
    """The vendor route serving the OpenAI/Codex family on this machine.

    OAUTH: the Codex CLI's own subscription session (no API key, no metered spend).
    AZURE: the configured Azure OpenAI gateway, authenticated by ``AZURE_OPENAI_API_KEY``.
    """

    OAUTH = "oauth"
    AZURE = "azure"


# The primary setting takes precedence over the older CLI auth-mode setting.
# Neither key presence nor the existence of a gateway URL opts in to billing.
# An explicit unknown value in the primary setting still falls back to OAuth.
CODEX_PROVIDER_ENV_VARS: tuple[str, ...] = ("AI_PROVIDER_CODEX", "CODEX_AUTH_MODE")

_AZURE_VALUES = frozenset({CodexProvider.AZURE.value, AZURE_OPENAI_ROUTE})

# The gateway endpoint is installation-specific and has no default.
# A missing URL leaves the route unconfigured even when a key is available.
# Use the OpenAI-compatible base URL, including its path prefix.
AZURE_GATEWAY_BASE_URL_ENV = "AZURE_OPENAI_BASE_URL"

# Gateway credentials use their own variable.
# OPENAI_API_KEY could authorize a different metered endpoint.
# Numbered keys preserve compatibility with deployments using a secondary key.
# Read the primary key first.
AZURE_GATEWAY_KEY_ENVS: tuple[str, ...] = ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_KEY_2")


def is_azure_gateway_backend(name: str) -> bool:
    """Whether the backend name identifies the Azure gateway transport."""
    return name in _AZURE_VALUES or normalize_route_label(name) == AZURE_OPENAI_ROUTE


def resolve_codex_provider() -> CodexProvider:
    """Return the configured Codex/GPT provider route, defaulting to OAuth.

    Fails closed: unset, empty, and unrecognized values all yield
    :data:`CodexProvider.OAUTH`, the non-metered subscription route.  An
    unrecognized value is logged at warning level rather than raised — a typo in a
    shell profile must not make every Codex call explode, and the safe route is
    the correct thing to fall back to.  Credential presence is never an input.
    """
    for var in CODEX_PROVIDER_ENV_VARS:
        raw = (os.environ.get(var) or "").strip().lower()
        if not raw:
            continue
        if is_azure_gateway_backend(raw):
            return CodexProvider.AZURE
        if raw == CodexProvider.OAUTH.value:
            return CodexProvider.OAUTH
        log.warning(
            "unrecognized_codex_provider",
            env_var=var,
            resolved=CodexProvider.OAUTH.value,
            recognized=sorted(_AZURE_VALUES | {CodexProvider.OAUTH.value}),
        )
        return CodexProvider.OAUTH
    return CodexProvider.OAUTH


def azure_gateway_key() -> str | None:
    """Return the configured gateway API key, or None when unset.

    Reads the primary setting before the numbered variant. The value is
    returned for a resolver to place in a credential handle; it must
    never be logged or echoed.
    """
    for var in AZURE_GATEWAY_KEY_ENVS:
        value = os.environ.get(var)
        if value:
            return value
    return None


def azure_gateway_base_url() -> str | None:
    """Return the gateway base URL, or None when unset."""
    return os.environ.get(AZURE_GATEWAY_BASE_URL_ENV) or None


def azure_gateway_configured() -> bool:
    """Whether the complete gateway credential pair is present.

    Both halves are required: a key with no URL has nowhere to go, and a URL with
    no key gets a 401.  Presence alone does NOT authorize the route — the caller
    must also see :data:`CodexProvider.AZURE` from
    :func:`resolve_codex_provider`.  Parallels ``auth._foundry_credentials_available``.
    """
    return bool(azure_gateway_key() and azure_gateway_base_url())
