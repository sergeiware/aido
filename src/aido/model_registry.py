"""Shared model→backend registry for per-call routing.

Provides a single source of truth for which backends serve which models and
which backends support which capabilities.  Both ``research.backends`` and
``cli_backends`` import from here to avoid a circular dependency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aido.provider_config import AZURE_OPENAI_ROUTE

# A Claude Code model-selector context-variant suffix, e.g. the ``[1m]`` in
# ``claude-opus-4-8[1m]`` (the 1M-context variant). CC-only notation — never a
# real API model id. Stripped during canonicalization (see canonical_anthropic_id).
_CONTEXT_VARIANT_SUFFIX_RE = re.compile(r"\[[^\]]*\]\s*$")

# ---------------------------------------------------------------------------
# Registry data
# ---------------------------------------------------------------------------

# Full model ID → list of backend names that serve it.
# Preference order within each list is documented but not enforced here —
# ``select_backend`` applies preference rules at call time.
MODEL_BACKEND_REGISTRY: dict[str, list[str]] = {
    "claude-opus-4-8": ["vertex", "bedrock"],
    # Vertex serves claude-sonnet-5; Foundry 403s it (model_access_denied) — probed
    # 2026-07-10. The `sonnet` alias resolves here via
    # ANTHROPIC_DEFAULT_SONNET_MODEL on a Vertex + Foundry host; without this entry the default
    # critic panel silently degraded to zero critics.
    "claude-sonnet-5": ["vertex", "bedrock"],
    # Available on both Vertex and Foundry
    "claude-opus-4-7": ["vertex", "foundry", "bedrock"],
    "claude-sonnet-4-6": ["vertex", "foundry", "bedrock"],
    # Foundry-only: Vertex does not expose Haiku 4.5
    "claude-haiku-4-5-20251001": ["foundry", "bedrock"],
    # Short alias form also maps to Foundry
    "claude-haiku-4-5": ["foundry", "bedrock"],
    "claude-opus-5": ["bedrock"],
}


@dataclass(frozen=True)
class TransportCapabilities:
    """Routing-time capability flags for a transport backend.

    Distinct from ModelCapabilities (per-(adapter, model) reasoning facts used
    by nodes). These are transport facts: does this backend support proxying a
    given server-side tool, regardless of which model is being called?
    """

    web_search: bool = False


# Backend name → transport capabilities.
# "web_search": backend can proxy the web_search_20250305 server-side tool.
TRANSPORT_CAPABILITIES: dict[str, TransportCapabilities] = {
    "vertex": TransportCapabilities(),
    "foundry": TransportCapabilities(web_search=True),
    "bedrock": TransportCapabilities(),
    # Codex resolves web search from its role profile, not from a model name.
    "codex:research": TransportCapabilities(web_search=True),
    "codex:review": TransportCapabilities(),
    "codex:implement": TransportCapabilities(),
    "codex:fix": TransportCapabilities(),
    "codex:test": TransportCapabilities(),
}

# Foundry deployment names. The Foundry gateway serves some models under a
# different name than the Anthropic API / Vertex snapshot ID. Notably Haiku 4.5
# is served as the un-dated "claude-haiku-4-5"; the dated snapshot
# "claude-haiku-4-5-20251001" returns 403 model_access_denied on Foundry. Callers
# that dispatch to Foundry must translate the model id at the call boundary so any
# upstream-resolved id reaches Foundry under the name it actually serves. Mirrors
# cmd_web._FOUNDRY_MODEL ("no date suffix on Foundry").
FOUNDRY_MODEL_NAMES: dict[str, str] = {
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
}


def foundry_model_name(model: str) -> str:
    """Return the Foundry deployment name for *model*.

    Returns *model* unchanged when no translation is needed. Use this at any
    point a call is dispatched to the Foundry backend, so an Anthropic-API /
    Vertex snapshot id (e.g. the dated Haiku) is rewritten to the un-dated alias
    the Foundry gateway actually serves.
    """
    return FOUNDRY_MODEL_NAMES.get(model, model)


#
#
BEDROCK_MODEL_NAMES: dict[str, str] = {
    "claude-opus-5": "us.anthropic.claude-opus-5",
    "claude-opus-4-8": "us.anthropic.claude-opus-4-8",
    "claude-opus-4-7": "us.anthropic.claude-opus-4-7",
    "claude-sonnet-5": "us.anthropic.claude-sonnet-5",
    "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
    "claude-haiku-4-5-20251001": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
    "claude-haiku-4-5": "us.anthropic.claude-haiku-4-5-20251001-v1:0",
}

_BEDROCK_TO_CANONICAL: dict[str, str] = {
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": "claude-haiku-4-5-20251001",
    **{
        bedrock_id: canonical
        for canonical, bedrock_id in BEDROCK_MODEL_NAMES.items()
        if canonical != "claude-haiku-4-5"
    },
}


def bedrock_model_name(model: str) -> str:
    """Return the Bedrock inference-profile id for *model*.

    ``BEDROCK_MODEL_NAMES`` is an explicit table because the mapping is not derivable by
    rule. Bedrock requires the ``us.`` cross-region inference-profile prefix: the bare
    ``anthropic.claude-*`` id that ``aws bedrock list-foundation-models`` prints 400s with
    "Invocation of model ID ... with on-demand throughput isn't supported". The dated
    Haiku also carries a ``-v1:0`` suffix the newer models lack, so
    ``us.anthropic.claude-haiku-4-5`` is rejected as an invalid identifier. Every entry
    was probed live against us-east-1 on 2026-08-04. ``_BEDROCK_TO_CANONICAL`` is the
    reverse table, built from the forward one so the two cannot drift; the dated Haiku
    wins the Bedrock id both Haiku aliases share, because it is the canonical key.

    Bedrock is not web_search-capable in ``TRANSPORT_CAPABILITIES``: its tool-type
    allowlist has no web tool, and ``web_search_20250305`` 400s, so a Bedrock backend
    does not restore ``aido websearch``.

    Raises :class:`BackendModelMismatchError` for a Claude model with no known Bedrock
    id: Bedrock rejects an untranslated id with an opaque 400, so failing here names the
    actual problem. A model id that is already a Bedrock profile id passes through, as
    does a non-Claude id (Bedrock hosts other providers' models under their own names).
    """
    if model in BEDROCK_MODEL_NAMES:
        return BEDROCK_MODEL_NAMES[model]
    if model in _BEDROCK_TO_CANONICAL or not model.startswith("claude-"):
        return model
    raise BackendModelMismatchError(
        f"Model '{model}' has no known Bedrock inference-profile id. "
        f"Bedrock requires the 'us.' cross-region profile form (e.g. "
        f"'us.anthropic.claude-sonnet-4-6'); add it to BEDROCK_MODEL_NAMES in "
        f"src/aido/model_registry.py after confirming Bedrock serves it. "
        f"Known: {sorted(BEDROCK_MODEL_NAMES)}."
    )


# ---------------------------------------------------------------------------
# OpenAI / GPT family axis
# ---------------------------------------------------------------------------

# The OpenAI family's model→backend registry. Structurally the sibling of
# MODEL_BACKEND_REGISTRY above, kept as a separate mapping because the two families
# share no model ids and no backend names: merging them would let a Claude
# capability query silently match a GPT entry.
# The configured Azure OpenAI gateway is the only non-OAuth route on this axis.
# There is deliberately no direct OpenAI API entry because auth._detect_family_hazards
# refuses direct API billing. A registry entry describes gateway model support only.
# The auth resolver separately requires explicit gateway selection, credentials,
# and a metered profile before the Responses transport can be used.
OPENAI_MODEL_BACKEND_REGISTRY: dict[str, list[str]] = {
    # Frontier tier. SINGLE-REGION (eastus2 only) per the live catalog — there is
    # no failover if that region degrades, unlike the multi-region 5.4/5.5 tier.
    "gpt-5.6-sol": [AZURE_OPENAI_ROUTE],
    "gpt-5.6-terra": [AZURE_OPENAI_ROUTE],
    "gpt-5.6-luna": [AZURE_OPENAI_ROUTE],
    # Codex-specialized. 3 regions (southcentralus, swedencentral, eastus2).
    "gpt-5.3-codex": [AZURE_OPENAI_ROUTE],
    # General tier, 3 regions (southcentralus, swedencentral, eastus2).
    "gpt-5.5": [AZURE_OPENAI_ROUTE],
}


# Gateway deployment names for OpenAI models. The direct sibling of
# FOUNDRY_MODEL_NAMES: the single boundary where a canonical model id is rewritten
# to the name one specific endpoint actually serves. Empty today because the
# gateway serves every registered model under its canonical id (confirmed against
# /info/models: deployment_name equals the id for all five). It exists so the
# translation has one home when that stops being true, exactly as the Foundry map
# absorbed Haiku's un-dated alias.
AZURE_OPENAI_MODEL_NAMES: dict[str, str] = {}


def azure_openai_model_name(model: str) -> str:
    """Return the Azure gateway deployment name for *model*.

    Returns *model* unchanged when no translation is needed. Call this wherever a
    request is dispatched to the gateway, so a canonical OpenAI model id is
    rewritten to the deployment name that endpoint serves.
    """
    return AZURE_OPENAI_MODEL_NAMES.get(model, model)


def openai_backends_for_model(model: str) -> list[str]:
    """Return the backend names serving OpenAI *model*.

    Returns an empty list for an unregistered model rather than raising — the
    same contract as :func:`backends_for_model` for the Claude axis. Callers that
    need fail-fast behaviour should use :func:`select_openai_backend`.
    """
    return list(OPENAI_MODEL_BACKEND_REGISTRY.get(model, []))


def select_openai_backend(model: str) -> str:
    """Return the backend that should serve OpenAI *model*.

    Raises :class:`BackendModelMismatchError` for an unregistered model, naming
    what IS registered — an unknown GPT id must fail loudly rather than default to
    a route whose billing aido cannot vouch for. There is no capability filter on
    this axis yet: every registered model is served by exactly one backend, so a
    preference rule would be untestable invention.
    """
    backends = OPENAI_MODEL_BACKEND_REGISTRY.get(model)
    if not backends:
        raise BackendModelMismatchError(
            f"Model '{model}' is not in OPENAI_MODEL_BACKEND_REGISTRY. "
            f"Registered OpenAI models: {sorted(OPENAI_MODEL_BACKEND_REGISTRY)}. "
            "Add it before routing calls through this model."
        )
    return backends[0]


# Models that do NOT support extended/"adaptive" thinking. Sending a thinking
# block to these 400s with "adaptive thinking is not supported on this model".
# Haiku 4.5 is reasoning-without-extended-thinking; Opus/Sonnet 4.x support it.
# Keyed in the canonical Anthropic form (both the dated and un-dated Haiku ids).
THINKING_UNSUPPORTED_MODELS: frozenset[str] = frozenset(
    {
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
    }
)


def model_supports_thinking(model: str) -> bool:
    """Return True if *model* supports extended/adaptive thinking.

    Normalises the Vertex publisher form (``model@version``) first. Haiku 4.5
    does not support thinking (the API rejects both ``{"type":"enabled"}`` and
    ``{"type":"adaptive"}``); Opus/Sonnet 4.x do. Unknown models default to
    True — assume capable and let the API fail loudly rather than silently
    stripping thinking from a model that wanted it.
    """
    return canonical_anthropic_id(model) not in THINKING_UNSUPPORTED_MODELS


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class BackendModelMismatchError(Exception):
    """Raised when no backend can serve a (model, capabilities) request.

    The message names the model, the required capabilities, and which backends
    DO serve the model (so the caller knows what to use instead).
    """


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------


def canonical_anthropic_id(model: str) -> str:
    """Convert a provider-specific model id to its Anthropic-API equivalent.

    Vertex AI names Claude publisher models ``<model>@<version>`` (e.g.
    ``claude-haiku-4-5@20251001``); the Anthropic API names the *same* pinned
    snapshot with a dash (``claude-haiku-4-5-20251001``). The two differ only by
    the ``@`` vs ``-`` separator. Returns *model* unchanged when there is no
    ``@`` (already an Anthropic dated id or a bare alias).

    Also strips a Claude Code context-variant selector suffix (``[1m]`` etc.):
    when a run is launched from inside a CC session, ``ANTHROPIC_DEFAULT_*_MODEL``
    is set to the CC model *selector* (e.g. ``claude-opus-4-8[1m]`` for the
    1M-context variant), which is not a real API model id — Vertex/Foundry reject
    it and the registry has no such key. The context variant is a request-time
    concern (default on Opus 4.8; a beta header on older models), not part of the
    model id, so the canonical id drops it.

    Likewise maps a Bedrock inference-profile id back to its canonical form
    (``us.anthropic.claude-opus-5`` → ``claude-opus-5``): on a Bedrock machine the
    ``ANTHROPIC_DEFAULT_*_MODEL`` pin is the Bedrock id, which is not a registry key, so
    without this ``select_backend`` would reject it as an unknown model.

    This is the single source of truth for the provider→Anthropic id mapping. Use
    it wherever a model id may arrive in a provider-specific form (e.g. from an
    ``ANTHROPIC_DEFAULT_*_MODEL`` env override pinned to a Vertex publisher or Bedrock
    profile id) so the canonical Anthropic form propagates to both backend routing and
    the per-backend deployment-name translation (``foundry_model_name`` /
    ``bedrock_model_name`` / ``_APIBackend._deployment_model``).
    """
    model = _CONTEXT_VARIANT_SUFFIX_RE.sub("", model)
    bedrock_canonical = _BEDROCK_TO_CANONICAL.get(model)
    if bedrock_canonical is not None:
        return bedrock_canonical
    return model.replace("@", "-", 1) if "@" in model else model


def _normalize_model(model: str) -> str:
    """Return the canonical registry key for *model*.

    Resolves the Vertex publisher-model form ``<model>@<version>`` (e.g.
    ``claude-haiku-4-5@20251001``) to the dash-dated Anthropic registry key
    (``claude-haiku-4-5-20251001``) or, when only the undated alias is
    registered (opus/sonnet), to the base form (``claude-opus-4-7``). This lets
    a Vertex-style id reaching ``select_backend`` resolve to the same entry as
    its Anthropic-API counterpart instead of failing as "unknown model".

    Candidate order: the id as-is, then the Anthropic-canonical form
    (``@``→``-``), then the base before ``@``. The first candidate that is a
    registry key wins. A genuinely unknown model is returned unchanged so
    callers still fail loud.
    """
    if model in MODEL_BACKEND_REGISTRY:
        return model
    canonical = canonical_anthropic_id(model)
    if canonical in MODEL_BACKEND_REGISTRY:
        return canonical
    base = model.partition("@")[0]
    if base in MODEL_BACKEND_REGISTRY:
        return base
    return model


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def backends_for_model(model: str) -> list[str]:
    """Return the list of backend names that serve *model*.

    Returns an empty list (not an error) if the model is not in the registry.
    Callers that want fail-fast behaviour on unknown models should use
    ``select_backend`` instead.
    """
    return list(MODEL_BACKEND_REGISTRY.get(_normalize_model(model), []))


def backend_supports(backend: str, capability: str) -> bool:
    """Return True if *backend* advertises support for *capability*.

    *capability* must be a field name on TransportCapabilities (e.g. "web_search").
    Unknown capability names return False rather than raising.
    """
    caps = TRANSPORT_CAPABILITIES.get(backend)
    if caps is None:
        if backend.startswith("codex:"):
            raise ValueError(f"Unregistered Codex role {backend!r}")
        return False
    return bool(getattr(caps, capability, False))


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------


def select_backend(model: str, *, capabilities: set[str] = frozenset()) -> str:
    """Return the backend name that should handle a call for *model*.

    Selection rules:
    1. The backend must appear in ``MODEL_BACKEND_REGISTRY[model]``.
    2. The backend must support every capability in *capabilities*.
    3. When multiple backends qualify, prefer ``"vertex"`` UNLESS a required
       capability (e.g. ``"web_search"``) forces ``"foundry"``.

    Raises ``BackendModelMismatchError`` if:
    - *model* is not in the registry (unknown model → loud failure).
    - No single backend satisfies both the model and all capabilities.
    """
    norm = _normalize_model(model)

    backends = MODEL_BACKEND_REGISTRY.get(norm)
    if backends is None:
        raise BackendModelMismatchError(
            f"Model '{model}' is not in MODEL_BACKEND_REGISTRY. "
            "Add it before routing calls through this model."
        )

    # Filter to backends that satisfy every required capability.
    candidates = [b for b in backends if all(backend_supports(b, cap) for cap in capabilities)]

    if not candidates:
        backends_serving = backends_for_model(model)
        cap_list = ", ".join(sorted(capabilities)) if capabilities else "(none)"
        raise BackendModelMismatchError(
            f"No backend can serve model='{model}' with capabilities={{{cap_list}}}. "
            f"Backends that serve this model: {backends_serving}. "
            f"Backends that support the required capabilities: "
            f"{[b for b in TRANSPORT_CAPABILITIES if all(backend_supports(b, c) for c in capabilities)]}."
        )

    # Preference: vertex first (richer model access), unless not in candidates.
    if "vertex" in candidates:
        return "vertex"
    return candidates[0]
