"""MessagesBackend Strategy Pattern — direct Anthropic SDK + CC Agent paths (TASK-0 T-02).

Backend selection via AIDO_CLAUDE_BACKEND env var:
  auto (default)        — vertex if ANTHROPIC_VERTEX_PROJECT_ID present (and no direct key),
                          api if ANTHROPIC_API_KEY or ANTHROPIC_FOUNDRY_API_KEY_1/FOUNDRY_API_KEY present,
                          bedrock if CLAUDE_CODE_USE_BEDROCK + AWS credentials present,
                          cc_agent otherwise
  api                   — direct Anthropic SDK calls (requires ANTHROPIC_API_KEY or
                          ANTHROPIC_FOUNDRY_API_KEY_1/FOUNDRY_API_KEY); falls back to vertex if Vertex env
                          vars are set and no direct key is available, then to bedrock
  vertex                — Anthropic Vertex AI backend (requires ANTHROPIC_VERTEX_PROJECT_ID
                          and CLOUD_ML_REGION or ANTHROPIC_VERTEX_REGION)
  bedrock               — Anthropic Bedrock backend (requires CLAUDE_CODE_USE_BEDROCK=1 and
                          AWS credentials from the standard chain)
  cc_agent              — existing CC Agent tool path
  api_with_cc_fallback  — api primary, cc_agent on UnsupportedOperationError
  disabled              — raises DisabledError on any call

Foundry gateway: set ANTHROPIC_FOUNDRY_API_KEY_1 (primary) + ANTHROPIC_FOUNDRY_BASE_URL +
CLAUDE_CODE_USE_FOUNDRY=1. ANTHROPIC_FOUNDRY_API_KEY_2 is the backup. Legacy
ANTHROPIC_FOUNDRY_API_KEY also accepted.
Vertex AI (GCP): set ANTHROPIC_VERTEX_PROJECT_ID + CLOUD_ML_REGION (or ANTHROPIC_VERTEX_REGION).
AWS Bedrock: set CLAUDE_CODE_USE_BEDROCK=1; credentials come from the AWS
chain (container/instance role, env, or SSO profile) and the region from
ANTHROPIC_BEDROCK_REGION / AWS_REGION / AWS_DEFAULT_REGION. Bedrock does NOT proxy the
server-side web_search tool, so it does not restore `aido websearch`.
Auto mode picks these up when ANTHROPIC_API_KEY is absent.

_APIBackend lazy-imports anthropic so machines without the key don't fail at
import time. anthropic is only imported when _APIBackend is instantiated.
"""

from __future__ import annotations

# pragma: no mutate start
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import structlog

from aido.dispatch import AuthorizedInvoke
from aido.families import Family

if TYPE_CHECKING:
    from aido.auth import AuthGrant

log = structlog.get_logger("aido.research.backends")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnsupportedOperationError(Exception):
    """Raised by a backend that doesn't support the requested operation."""


class DisabledError(Exception):
    """Raised by DisabledBackend on any call."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class BackendConfig:
    """Backend selection config. Mirrors research_config.BackendConfig."""

    backend: str = (
        "auto"  # auto | api | vertex | bedrock | cc_agent | api_with_cc_fallback | disabled
    )
    api_key: str | None = None
    base_url: str | None = None  # e.g. Foundry gateway URL


# ---------------------------------------------------------------------------
# Capabilities + option contract (TASK-0 Phase 1 / D8-D9)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelCapabilities:
    """Per-(adapter, model) reasoning capabilities, used by nodes to decide how
    to drive a model (D8).

    Distinct from:
    - TransportCapabilities (model_registry): routing facts per transport backend
      (e.g. "can Foundry proxy the web_search tool?"), consumed by select_backend.
    - availability: which models a profile allows (AD-3 allowlist)
    - strategy selection: per-spec config choice (D5 retrieval field)

    The adapter provides the default; the model registry may override
    per (adapter, model) in a future phase.
    """

    supports_thinking: bool = False
    supports_batch: bool = False
    supports_web_search: bool = False
    supports_structured_output: bool = False

    @classmethod
    def for_family(cls, family: Family) -> ModelCapabilities:
        """Return the model-axis defaults for a dispatcher family."""
        if family is Family.CODEX:
            return cls(supports_thinking=True, supports_structured_output=True)
        if family is Family.CLAUDE:
            # Claude's CLI accepts a JSON schema, but its bridge does not accept
            # explicit thinking blocks.  Keep these independently represented:
            # the analyst needs structured output without changing research-call
            # routing that relies on the latter capability.
            return cls(supports_structured_output=True)
        return cls()


@dataclass(frozen=True)
class OptionSpec:
    """Declarative spec for one backend config option (D9).

    Used by option_spec(model) to build the per-backend schema, and by
    validate_config(model, options) to check against it.
    """

    type: type
    default: Any
    description: str = ""
    required_capability: str | None = None  # attribute name on ModelCapabilities
    allowed_values: tuple | None = None  # None = any value of the declared type


# CC Agent model alias → Anthropic API model ID (defaults when no env override).
# These are CANONICAL Anthropic ids (dated snapshots for Haiku). Per-backend
# deployment-name differences (e.g. Foundry's un-dated Haiku) are NOT handled
# here — they are translated at the backend boundary (_APIBackend._deployment_model,
# TASK-0), so this stays a clean alias→canonical-id map.
_CLAUDE_MODEL_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-7",
    "sonnet": "claude-sonnet-4-6",
    "haiku": "claude-haiku-4-5-20251001",
}

# Env vars that override model aliases (e.g. Foundry gateway may pin specific versions)
_MODEL_ALIAS_ENV: dict[str, str] = {
    "opus": "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "sonnet": "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "haiku": "ANTHROPIC_DEFAULT_HAIKU_MODEL",
}


def _alias_env_var(alias_lower: str, provider: str | None) -> str | None:
    """The env var that pins ``alias_lower`` for ``provider`` (generic when None).

    Provider-specific: ``ANTHROPIC_{PROVIDER}_DEFAULT_{ALIAS}_MODEL``; generic:
    ``ANTHROPIC_DEFAULT_{ALIAS}_MODEL`` (``_MODEL_ALIAS_ENV``). None for a
    non-alias name on the generic path.
    """
    if provider is not None:
        return f"ANTHROPIC_{provider.upper()}_DEFAULT_{alias_lower.upper()}_MODEL"
    return _MODEL_ALIAS_ENV.get(alias_lower)


def _resolve_env_id(alias: str, provider: str | None) -> str | None:
    """Canonical id from a full-id arg or the ``.bashrc`` env override, else None.

    Shared core of :func:`resolve_claude_model` and :func:`resolve_for_backend`
    (they differ only in the *no env* fallback). A full id (``claude-…``) or a
    Vertex publisher id (``<model>@<version>``) is canonicalized to the Anthropic
    dash form so `select_backend` / deployment translation (neither recognises the
    ``@`` form) get a consistent id. The provider path reads only its own env var —
    it intentionally skips the generic override (F-6) so an alternate provider is
    never pinned to the primary's generic model. Returns None when no env pin
    applies (leaving the fallback to the caller).
    """
    from aido.model_registry import canonical_anthropic_id

    if alias.startswith("claude-"):
        return canonical_anthropic_id(alias)
    env_var = _alias_env_var(alias.lower(), provider)
    val = os.environ.get(env_var) if env_var else None
    return canonical_anthropic_id(val) if val else None


def resolve_claude_model(alias: str, provider: str | None = None) -> str:
    """Resolve a CC Agent model alias to a concrete Anthropic model id.

    Precedence: full-id passthrough → env override (provider-specific when
    ``provider`` given, else generic) → built-in ``_CLAUDE_MODEL_ALIASES`` default.
    Returns the CANONICAL Anthropic id; per-backend deployment-name translation
    (e.g. Foundry's un-dated Haiku) happens at the backend boundary
    (``_APIBackend._deployment_model``, TASK-0), not here.
    """
    resolved = _resolve_env_id(alias, provider)
    if resolved is not None:
        return resolved
    return _CLAUDE_MODEL_ALIASES.get(alias.lower(), alias)


class ModelResolutionError(RuntimeError):
    """A concrete-id backend was asked to resolve an alias with no env override.

    Raised by :func:`resolve_for_backend` (TASK-0 D-1(b) fail-hard): on the
    API / Vertex / Foundry transports a concrete model id is required and
    ``.bashrc`` is the sole authority for which version runs. When the env var is
    unset there is deliberately **no** hardcoded default — the caller gets a loud,
    actionable failure instead of a silently-stale hardcoded version.
    """


def resolve_for_backend(alias: str, *, provider: str | None = None) -> str:
    """Like :func:`resolve_claude_model` but **fail-hard** instead of the default.

    Used by the API / Vertex / Foundry backends where the transport needs a
    concrete id. A full id passes through; a known Claude alias resolves from the
    env pin (provider-specific or generic, F-6 skip preserved) or **raises
    :class:`ModelResolutionError` when unset** — no hardcoded fallback (D-1(b)).
    A non-Claude / unknown alias (e.g. a Gemini id) passes through unchanged. The
    personal-cli / Max path never calls this — ``CLIBridgeBackend`` forwards the bare
    alias to ``claude --model`` so the CLI resolves the latest version.
    """
    alias_lower = alias.lower()
    if not alias.startswith("claude-") and alias_lower not in _CLAUDE_MODEL_ALIASES:
        return alias  # non-Claude / bespoke — not governed by the Claude id contract
    resolved = _resolve_env_id(alias, provider)
    if resolved is not None:
        return resolved
    env_var = _alias_env_var(alias_lower, provider)
    raise ModelResolutionError(
        f"Cannot resolve Claude alias '{alias}' for the "
        f"{provider or 'direct-API'} backend: {env_var} is unset. "
        f"Set it in your shell env (.bashrc) to the model version this backend should "
        f"run — e.g. `export {env_var}=claude-{alias_lower}-5`. "
        f"aido will not fall back to a hardcoded version (TASK-0: no silent stale models)."
    )


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class MessagesBackend(ABC):
    """Messages-port strategy interface for Claude model calls."""

    # Maps budget_tokens thresholds to Anthropic API effort levels (descending order).
    _BUDGET_TO_EFFORT: ClassVar[list[tuple[int, str]]] = [
        (10000, "xhigh"),
        (6000, "high"),
        (2000, "medium"),
    ]

    def _adapt_thinking(self, thinking: dict | None, call_kwargs: dict[str, Any]) -> dict | None:
        """Convert enabled thinking to adaptive format required by Claude 4+ models.

        Claude 4.x does not accept {"type": "enabled", "budget_tokens": N}.
        It requires {"type": "adaptive"} with output_config.effort.
        budget_tokens is mapped to effort level; call_kwargs is mutated in place.
        """
        if thinking is None or thinking.get("type") != "enabled":
            return thinking
        # Models without extended/adaptive thinking (e.g. Haiku 4.5) 400 on any
        # thinking block. Drop it rather than translate it — the call still runs,
        # just without thinking. (Fixes provenance_extraction, which routes to
        # Haiku with an effort budget.) Single chokepoint for every backend.
        from aido.model_registry import model_supports_thinking

        model = call_kwargs.get("model", "")
        if model and not model_supports_thinking(model):
            log.debug("thinking_dropped_unsupported_model", model=model)
            return None
        budget = int(thinking.get("budget_tokens", 8000))
        effort = "low"
        for threshold, level in self._BUDGET_TO_EFFORT:
            if budget >= threshold:
                effort = level
                break
        existing = call_kwargs.get("output_config") or {}
        if isinstance(existing, dict):
            call_kwargs["output_config"] = {**existing, "effort": effort}
        log.debug("thinking_adapted", budget_tokens=budget, effort=effort)
        return {"type": "adaptive"}

    @abstractmethod
    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Single-turn message. Returns anthropic.types.Message or equivalent."""
        ...

    @abstractmethod
    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Any:
        """Structured output call. Returns a parsed Pydantic instance."""
        ...

    @abstractmethod
    def batch_create(self, requests: list[dict]) -> list[Any]:
        """Batch API call. Raises UnsupportedOperationError if not supported."""
        ...

    @property
    @abstractmethod
    def supports_thinking(self) -> bool: ...

    @property
    @abstractmethod
    def supports_batch(self) -> bool: ...

    @property
    @abstractmethod
    def supports_web_search(self) -> bool: ...

    @property
    def supports_structured_output(self) -> bool:
        """Whether this transport can constrain its final response to a schema."""
        return False

    # -- capability contract (TASK-0 Phase 1 / D8-D9) --

    @property
    def capabilities(self) -> ModelCapabilities:
        """Adapter's default capability advertisement (D8).

        Derived from the existing supports_* bool properties so there is a
        single source of truth per adapter. Override per (adapter, model) via
        the model registry in a future phase.
        """
        return ModelCapabilities(
            supports_thinking=self.supports_thinking,
            supports_batch=self.supports_batch,
            supports_web_search=self.supports_web_search,
            supports_structured_output=self.supports_structured_output,
        )

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        """Declarative option schema for this backend + model (D9).

        Keys are config option names.  The default implementation returns an
        empty dict (no options declared).  Adapters override to list capability-
        gated options (e.g. ``thinking``) so the graph-wide preflight can
        validate configs before any LLM call.
        """
        return {}

    def validate_config(self, model: str, options: dict[str, Any]) -> None:
        """Validate *options* against option_spec + capabilities (D9).

        Raises ValueError naming the offending key on:
        - unknown option key (not in option_spec)
        - value outside OptionSpec.allowed_values
        - capability-gated option used on an incapable backend

        The default implementation validates using option_spec(); adapters may
        override for cross-field checks beyond what the spec expresses.
        """
        spec = self.option_spec(model)
        caps = self.capabilities
        for key, val in options.items():
            if key not in spec:
                raise ValueError(
                    f"Unknown option '{key}' for {type(self).__name__} (model={model!r}). "
                    f"Known options: {sorted(spec)}"
                )
            s = spec[key]
            if s.allowed_values is not None and val not in s.allowed_values:
                raise ValueError(
                    f"Option '{key}': value {val!r} not in allowed values "
                    f"{list(s.allowed_values)} (backend={type(self).__name__}, model={model!r})"
                )
            if s.required_capability is not None and not getattr(
                caps, s.required_capability, False
            ):
                raise ValueError(
                    f"Option '{key}' requires capability '{s.required_capability}' "
                    f"but {type(self).__name__} does not support it (model={model!r})"
                )


# ---------------------------------------------------------------------------
# _APIBackend — direct Anthropic SDK
# ---------------------------------------------------------------------------


class _APIBackend(MessagesBackend):
    """Direct Anthropic SDK backend with prompt caching + token tracking (D2, D8)."""

    def __init__(
        self,
        grant: AuthGrant,
        *,
        base_url: str | None = None,
        model_name_map: dict[str, str] | None = None,
    ) -> None:
        from aido.auth import AuthGrant, AuthRoute
        from aido.families import Family

        if not isinstance(grant, AuthGrant):
            raise TypeError("_APIBackend requires a resolver-produced AuthGrant")
        if grant.target.family is not Family.CLAUDE or grant.route is not AuthRoute.PROVIDER:
            raise TypeError("_APIBackend requires a Claude provider AuthGrant")
        # Lazy import — only fail if actually used on a machine without the key
        import anthropic as _anthropic

        resolved_key = grant._consume(grant.route)._secret
        if not resolved_key:
            raise ValueError("The resolved provider grant has no Foundry credential material.")
        resolved_url = base_url or os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
        self._client = _anthropic.Anthropic(
            api_key=resolved_key,
            **({"base_url": resolved_url} if resolved_url else {}),
        )
        self._anthropic = _anthropic
        self._is_gateway = bool(resolved_url)
        # Foundry supports web_search_20250305 even though it uses a custom base_url.
        self._is_foundry = bool(resolved_url)
        # TASK-0: deployment-name translation. The Foundry gateway serves some
        # models under un-dated deployment names (notably Haiku 4.5 as
        # "claude-haiku-4-5"; the dated snapshot 403s as model_access_denied).
        # This is the single boundary where a canonical Anthropic-API / Vertex
        # model id is rewritten to the name the target endpoint actually serves —
        # so callers never need to know per-backend naming. Applies to any
        # gateway-pointed backend (Foundry is the only gateway in aido); direct
        # anthropic.com backends keep canonical (dated) ids. Explicit map wins.
        if model_name_map is not None:
            self._model_name_map = model_name_map
        else:
            from aido.model_registry import FOUNDRY_MODEL_NAMES

            self._model_name_map = dict(FOUNDRY_MODEL_NAMES) if self._is_gateway else {}

    def _deployment_model(self, model: str) -> str:
        """Resolve an alias to a concrete id, then translate to this endpoint's deployment name.

        TASK-0: the pre-dispatch node sites (the 7 that feed CLIBridgeBackend)
        no longer pre-resolve — they pass the bare alias (or an explicit full id)
        to the backend. (The (K) validation / API-only / routing sites keep
        resolving via ``resolve_claude_model`` — see the T-00 inventory.) This is
        the single API-boundary chokepoint (create + parse both call it), so
        resolution happens here:
        ``resolve_for_backend`` env-authoritatively resolves the alias (fail-hard
        when unset — D-1(b)), using the generic env (``provider=None``) to exactly
        preserve the prior node-side resolution source. A full concrete id passes
        through unchanged. Then the TASK-0 deployment-name translation runs
        (no-op for any model not in the backend's name map, and for non-gateway
        backends with an empty map).
        """
        model = resolve_for_backend(model)
        call_model = self._model_name_map.get(model, model)
        if call_model != model:
            log.info("api_backend_model_name_translated", requested=model, deployment=call_model)
        return call_model

    # -- capability properties --

    @property
    def supports_thinking(self) -> bool:
        return True

    @property
    def supports_batch(self) -> bool:
        return True

    @property
    def supports_web_search(self) -> bool:
        return not self._is_gateway or self._is_foundry

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        return {
            "thinking": OptionSpec(
                type=bool,
                default=False,
                description="Enable extended thinking (adaptive thinking on Claude 4.x)",
                required_capability="supports_thinking",
            ),
        }

    # -- core methods --

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Single-turn call with prompt caching on system prompt (D2)."""
        model = self._deployment_model(model)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # Ephemeral cache_control on system prompt (D2 prompt caching).
        # Skip system parameter entirely when empty — Anthropic API rejects
        # cache_control on empty text blocks with
        # "system.0: cache_control cannot be set for empty text blocks".
        # Matches the conditional pattern in the batch path (line ~305).
        if system and system.strip():
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        adapted_thinking = self._adapt_thinking(thinking, call_kwargs)
        if adapted_thinking is not None:
            call_kwargs["thinking"] = adapted_thinking
        if tools is not None:
            call_kwargs["tools"] = tools
        call_kwargs.update(kwargs)

        response = self._client.messages.create(**call_kwargs)
        self._log_usage(model, response)
        self._write_thinking(model, response)
        return response

    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Any:
        """Structured output via tool_use extraction."""
        import json as _json

        model = self._deployment_model(model)
        schema = (
            response_format.model_json_schema()
            if hasattr(response_format, "model_json_schema")
            else {}
        )
        tool_def = {
            "name": "structured_output",
            "description": "Return structured output as JSON",
            "input_schema": schema,
        }
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "tools": [tool_def],
            "tool_choice": {"type": "tool", "name": "structured_output"},
        }
        if system:
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        call_kwargs.update(kwargs)
        response = self._client.messages.create(**call_kwargs)
        self._log_usage(model, response)
        for block in response.content:
            if block.type == "tool_use" and block.name == "structured_output":
                raw = block.input
                if isinstance(raw, str):
                    raw = _json.loads(raw)
                return response_format(**raw)
        raise ValueError("parse(): no structured_output tool_use block in response")

    def batch_create(self, requests: list[dict]) -> list[Any]:
        """Batch API submission — polls until complete."""
        batch = self._client.messages.batches.create(requests=requests)
        batch_id = batch.id
        log.info("batch_create_submitted", batch_id=batch_id, count=len(requests))

        while True:
            status = self._client.messages.batches.retrieve(batch_id)
            if status.processing_status == "ended":
                break
            time.sleep(2)

        results = []
        for result in self._client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                results.append(result.result.message)
            else:
                log.warning(
                    "batch_request_failed",
                    batch_id=batch_id,
                    error=str(result.result),
                )
                results.append(None)
        return results

    # -- private helpers --

    def _log_usage(self, model: str, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        record = {
            "model": model,
            "input_tokens": getattr(usage, "input_tokens", 0),
            "output_tokens": getattr(usage, "output_tokens", 0),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        }
        log.debug("api_token_usage", **record)

    def _write_thinking(self, model: str, response: Any) -> None:
        thinking_blocks = [
            b for b in getattr(response, "content", []) if getattr(b, "type", "") == "thinking"
        ]
        if not thinking_blocks:
            return
        run_id = os.environ.get("AIDO_RUN_ID", "unknown")
        out_dir = Path.home() / ".aido" / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "thinking.jsonl"
        with out_path.open("a", encoding="utf-8") as fh:
            for block in thinking_blocks:
                text = getattr(block, "thinking", "")
                entry = {
                    "run_id": run_id,
                    "model": model,
                    "timestamp": time.time(),
                    "thinking_text": text,
                }
                fh.write(json.dumps(entry) + "\n")
                log.debug("thinking_block_written", run_id=run_id, chars=len(text))


# ---------------------------------------------------------------------------
# _VertexBackend — Anthropic Vertex AI SDK
# ---------------------------------------------------------------------------


def _resolve_vertex_region() -> str:
    """Return the GCP region for Vertex AI calls.

    Check order: ANTHROPIC_VERTEX_REGION → CLOUD_ML_REGION → us-east5 (default).
    """
    return (
        os.environ.get("ANTHROPIC_VERTEX_REGION") or os.environ.get("CLOUD_ML_REGION") or "us-east5"
    )


class _VertexBackend(MessagesBackend):
    """Anthropic Vertex AI backend — uses AnthropicVertex client.

    Requires ANTHROPIC_VERTEX_PROJECT_ID and CLOUD_ML_REGION (or
    ANTHROPIC_VERTEX_REGION). Supports extended thinking but not Batch API
    or built-in web search (Vertex does not expose those endpoints).
    """

    def __init__(
        self,
        grant: AuthGrant,
        *,
        project_id: str | None = None,
        region: str | None = None,
    ) -> None:
        from aido.auth import AuthGrant, AuthRoute
        from aido.families import Family

        if not isinstance(grant, AuthGrant):
            raise TypeError("_VertexBackend requires a resolver-produced AuthGrant")
        if grant.target.family is not Family.CLAUDE or grant.route is not AuthRoute.PROVIDER:
            raise TypeError("_VertexBackend requires a Claude provider AuthGrant")
        from anthropic import AnthropicVertex as _AnthropicVertex

        resolved_project = project_id or os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
        if not resolved_project:
            raise ValueError(
                "ANTHROPIC_VERTEX_PROJECT_ID is not set and no project_id was provided "
                "to _VertexBackend"
            )
        resolved_region = region or _resolve_vertex_region()
        self._client = _AnthropicVertex(project_id=resolved_project, region=resolved_region)
        self._anthropic = __import__("anthropic")
        log.debug("vertex_backend_init", project_id=resolved_project, region=resolved_region)

    # -- capability properties --

    @property
    def supports_thinking(self) -> bool:
        return True

    @property
    def supports_batch(self) -> bool:
        return False  # Vertex does not expose the Batch API

    @property
    def supports_web_search(self) -> bool:
        return False  # Vertex does not proxy the web_search built-in tool

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        return {
            "thinking": OptionSpec(
                type=bool,
                default=False,
                description="Enable extended thinking (adaptive thinking on Claude 4.x)",
                required_capability="supports_thinking",
            ),
        }

    # -- core methods --

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Any:
        # TASK-0: resolve the alias env-authoritatively at the backend boundary
        # (nodes pass the bare alias). Vertex needs a concrete id; fail-hard when
        # the env var is unset (D-1(b)). Full ids pass through unchanged.
        model = resolve_for_backend(model)
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        # Same empty-system guard as _APIBackend.create() — Anthropic API
        # rejects cache_control on empty text blocks.
        if system and system.strip():
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        call_kwargs.update(kwargs)
        adapted_thinking = self._adapt_thinking(thinking, call_kwargs)
        if adapted_thinking is not None:
            call_kwargs["thinking"] = adapted_thinking
        if tools is not None:
            call_kwargs["tools"] = tools

        response = self._client.messages.create(**call_kwargs)
        self._log_usage(model, response)
        self._write_thinking(model, response)
        return response

    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Any:
        import json as _json

        # TASK-0: resolve the alias env-authoritatively at the backend boundary.
        model = resolve_for_backend(model)
        schema = (
            response_format.model_json_schema()
            if hasattr(response_format, "model_json_schema")
            else {}
        )
        tool_def = {
            "name": "structured_output",
            "description": "Return structured output as JSON",
            "input_schema": schema,
        }
        call_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "tools": [tool_def],
            "tool_choice": {"type": "tool", "name": "structured_output"},
        }
        if system:
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        call_kwargs.update(kwargs)
        response = self._client.messages.create(**call_kwargs)
        self._log_usage(model, response)
        for block in response.content:
            if block.type == "tool_use" and block.name == "structured_output":
                raw = block.input
                if isinstance(raw, str):
                    raw = _json.loads(raw)
                return response_format(**raw)
        raise ValueError("parse(): no structured_output tool_use block in response")

    def batch_create(self, requests: list[dict]) -> list[Any]:
        raise UnsupportedOperationError("_VertexBackend does not support Batch API")

    # -- private helpers (shared with _APIBackend) --

    def _log_usage(self, model: str, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        record = {
            "model": model,
            "input_tokens": getattr(usage, "input_tokens", 0),
            "output_tokens": getattr(usage, "output_tokens", 0),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        }
        log.debug("vertex_token_usage", **record)

    def _write_thinking(self, model: str, response: Any) -> None:
        thinking_blocks = [
            b for b in getattr(response, "content", []) if getattr(b, "type", "") == "thinking"
        ]
        if not thinking_blocks:
            return
        run_id = os.environ.get("AIDO_RUN_ID", "unknown")
        out_dir = Path.home() / ".aido" / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "thinking.jsonl"
        with out_path.open("a", encoding="utf-8") as fh:
            for block in thinking_blocks:
                text = getattr(block, "thinking", "")
                entry = {
                    "run_id": run_id,
                    "model": model,
                    "timestamp": time.time(),
                    "thinking_text": text,
                }
                fh.write(json.dumps(entry) + "\n")
                log.debug("thinking_block_written", run_id=run_id, chars=len(text))


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


def _resolve_bedrock_region() -> str:
    """Return the AWS region for Bedrock calls.

    Check order: ANTHROPIC_BEDROCK_REGION → AWS_REGION → AWS_DEFAULT_REGION → us-east-1.
    """
    return (
        os.environ.get("ANTHROPIC_BEDROCK_REGION")
        or os.environ.get("AWS_REGION")
        or os.environ.get("AWS_DEFAULT_REGION")
        or "us-east-1"
    )


def _aws_credentials_available() -> bool:
    """Whether the AWS credential chain can produce credentials for Bedrock.

    Deliberately delegates to botocore rather than probing env vars: in a
    SageMaker space no ``AWS_ACCESS_KEY_ID`` exists at all — credentials come from the
    space's container role via ``AWS_CONTAINER_CREDENTIALS_RELATIVE_URI``. An env-var
    check would report "no credentials" on exactly the machine Bedrock is for. Resolution
    is local and cached (no STS round trip for a container/instance role). Returns False
    rather than raising when botocore is absent or the chain is empty, so auto-detection
    can fall through to another backend.
    """
    try:
        import botocore.session
    except ImportError:
        return False
    try:
        return botocore.session.get_session().get_credentials() is not None
    except Exception:  # noqa: BLE001 — any chain failure means "no usable credentials"
        return False


class _BedrockBackend(MessagesBackend):
    """Anthropic Bedrock backend — uses the AnthropicBedrock client.

    Credentials come from the standard AWS chain (env, container/instance role, SSO
    profile), not from an API key, so there is no secret for the grant to carry — the
    grant authorizes the route (``CLAUDE_CODE_USE_BEDROCK``), and AWS/IAM bills it.

    Supports extended thinking and prompt caching, but neither the Batch API ("The Batch
    API is not supported in Bedrock yet") nor the server-side web_search tool (Bedrock's
    tool-type allowlist has no web tool — probed 2026-08-04).
    """

    def __init__(self, grant: AuthGrant, *, region: str | None = None) -> None:
        from aido.auth import AuthGrant, AuthRoute
        from aido.families import Family

        if not isinstance(grant, AuthGrant):
            raise TypeError("_BedrockBackend requires a resolver-produced AuthGrant")
        if grant.target.family is not Family.CLAUDE or grant.route is not AuthRoute.PROVIDER:
            raise TypeError("_BedrockBackend requires a Claude provider AuthGrant")
        from anthropic import AnthropicBedrock as _AnthropicBedrock

        resolved_region = region or _resolve_bedrock_region()
        self._client = _AnthropicBedrock(aws_region=resolved_region)
        self._region = resolved_region
        log.debug("bedrock_backend_init", region=resolved_region)

    def _deployment_model(self, model: str) -> str:
        """Resolve an alias to a concrete id, then to the Bedrock inference-profile id.

        Two-step, mirroring ``_APIBackend._deployment_model``: ``resolve_for_backend``
        turns an alias into a concrete id env-authoritatively (fail-hard when unset,
        TASK-0 D-1(b)), then ``bedrock_model_name`` maps the canonical Anthropic id to
        the ``us.``-prefixed profile id Bedrock actually accepts. The canonicalization
        inside ``resolve_for_backend`` also means a pin already written in Bedrock form
        round-trips correctly instead of being rejected as an unknown model.
        """
        from aido.model_registry import bedrock_model_name

        model = resolve_for_backend(model, provider="bedrock")
        call_model = bedrock_model_name(model)
        if call_model != model:
            log.info(
                "bedrock_backend_model_name_translated", requested=model, deployment=call_model
            )
        return call_model

    # -- capability properties --

    @property
    def supports_thinking(self) -> bool:
        return True

    @property
    def supports_batch(self) -> bool:
        return False

    @property
    def supports_web_search(self) -> bool:
        return False

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        return {
            "thinking": OptionSpec(
                type=bool,
                default=False,
                description="Enable extended thinking (adaptive thinking on Claude 4.x)",
                required_capability="supports_thinking",
            ),
        }

    # -- core methods --

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Send a Messages call, translating the model id last.

        ``call_kwargs["model"]`` holds the canonical id while ``_adapt_thinking`` runs,
        because ``THINKING_UNSUPPORTED_MODELS`` is keyed by canonical id; the Bedrock
        profile id would leave thinking enabled on Haiku. The deployment id is
        substituted just before the call.
        """
        resolved = resolve_for_backend(model, provider="bedrock")
        call_kwargs: dict[str, Any] = {
            "model": resolved,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if system and system.strip():
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        call_kwargs.update(kwargs)
        adapted_thinking = self._adapt_thinking(thinking, call_kwargs)
        if adapted_thinking is not None:
            call_kwargs["thinking"] = adapted_thinking
        if tools is not None:
            call_kwargs["tools"] = tools

        call_model = self._deployment_model(resolved)
        call_kwargs["model"] = call_model
        response = self._client.messages.create(**call_kwargs)
        self._log_usage(call_model, response)
        self._write_thinking(call_model, response)
        return response

    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Any:
        """Return *response_format* built from the ``structured_output`` tool call.

        Scans every content block: Bedrock returns a ThinkingBlock first on
        thinking-capable models, so ``content[0]`` is not necessarily the tool call.
        """
        import json as _json

        call_model = self._deployment_model(model)
        schema = (
            response_format.model_json_schema()
            if hasattr(response_format, "model_json_schema")
            else {}
        )
        tool_def = {
            "name": "structured_output",
            "description": "Return structured output as JSON",
            "input_schema": schema,
        }
        call_kwargs: dict[str, Any] = {
            "model": call_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "tools": [tool_def],
            "tool_choice": {"type": "tool", "name": "structured_output"},
        }
        if system:
            call_kwargs["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        call_kwargs.update(kwargs)
        response = self._client.messages.create(**call_kwargs)
        self._log_usage(call_model, response)
        for block in response.content:
            if block.type == "tool_use" and block.name == "structured_output":
                raw = block.input
                if isinstance(raw, str):
                    raw = _json.loads(raw)
                return response_format(**raw)
        raise ValueError("parse(): no structured_output tool_use block in response")

    def batch_create(self, requests: list[dict]) -> list[Any]:
        raise UnsupportedOperationError("_BedrockBackend does not support Batch API")

    def _log_usage(self, model: str, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        record = {
            "model": model,
            "input_tokens": getattr(usage, "input_tokens", 0),
            "output_tokens": getattr(usage, "output_tokens", 0),
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0),
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0),
        }
        log.debug("bedrock_token_usage", **record)

    def _write_thinking(self, model: str, response: Any) -> None:
        thinking_blocks = [
            b for b in getattr(response, "content", []) if getattr(b, "type", "") == "thinking"
        ]
        if not thinking_blocks:
            return
        run_id = os.environ.get("AIDO_RUN_ID", "unknown")
        out_dir = Path.home() / ".aido" / "runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "thinking.jsonl"
        with out_path.open("a", encoding="utf-8") as fh:
            for block in thinking_blocks:
                text = getattr(block, "thinking", "")
                entry = {
                    "run_id": run_id,
                    "model": model,
                    "timestamp": time.time(),
                    "thinking_text": text,
                }
                fh.write(json.dumps(entry) + "\n")
                log.debug("thinking_block_written", run_id=run_id, chars=len(text))


# ---------------------------------------------------------------------------
# CLI bridge — the research messages port attenuated to AuthorizedInvoke
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BridgeTextBlock:
    type: str
    text: str


@dataclass(frozen=True)
class _BridgeResponse:
    content: list[_BridgeTextBlock]
    model: str
    success: bool
    error: str | None = None
    usage: dict | None = None


# pragma: no mutate end


class CLIBridgeBackend(MessagesBackend):
    """Messages-port view of one narrow, request-authorizing invocation capability."""

    def __init__(
        self,
        invoke: AuthorizedInvoke | None = None,
        *,
        family: Family = Family.CLAUDE,
    ) -> None:
        if invoke is None:
            from aido.dispatch import build_authorized_invoke, build_dispatcher

            invoke = build_authorized_invoke(build_dispatcher())
        self._invoke = invoke
        self._family = family

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities.for_family(self._family)

    @property
    def supports_thinking(self) -> bool:
        return self.capabilities.supports_thinking

    @property
    def supports_batch(self) -> bool:
        return self.capabilities.supports_batch

    @property
    def supports_web_search(self) -> bool:
        return self.capabilities.supports_web_search

    @property
    def supports_structured_output(self) -> bool:
        return self.capabilities.supports_structured_output

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        return {
            "thinking": OptionSpec(
                type=bool,
                default=False,
                description="No-op: the CLI manages its own reasoning mode.",
            )
        }

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> _BridgeResponse:
        if thinking is not None:
            raise UnsupportedOperationError(
                f"CLIBridgeBackend for {self._family.value} does not support thinking blocks"
            )
        from aido.auth import CallTarget, Operation
        from aido.backends.turn import TurnRequest

        prompt_parts = [system] if system else []
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                prompt_parts.append(content)
            elif isinstance(content, list):
                prompt_parts.extend(
                    block["text"]
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text" and "text" in block
                )
        response = self._invoke(
            CallTarget(self._family, Operation.GENERAL, model, "messages"),
            TurnRequest("\n\n".join(prompt_parts), model, max_turns=1),
        )
        return _BridgeResponse(
            [_BridgeTextBlock("text", response.content or "")],
            response.model,
            response.success,
            response.error,
            response.usage,
        )

    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> _BridgeResponse:
        return self.create(
            model=model,
            messages=messages,
            system=system or "",
            max_tokens=max_tokens,
        )

    def batch_create(self, requests: list[dict]) -> list[Any]:
        raise UnsupportedOperationError(
            f"CLIBridgeBackend for {self._family.value} does not support batch_create"
        )


# pragma: no mutate start

# ---------------------------------------------------------------------------
# FallbackBackend
# ---------------------------------------------------------------------------


class FallbackBackend(MessagesBackend):
    """Delegates to primary; catches UnsupportedOperationError and falls back."""

    def __init__(self, primary: MessagesBackend, fallback: MessagesBackend) -> None:
        self._primary = primary
        self._fallback = fallback

    @property
    def supports_thinking(self) -> bool:
        return self._primary.supports_thinking or self._fallback.supports_thinking

    @property
    def supports_batch(self) -> bool:
        return self._primary.supports_batch or self._fallback.supports_batch

    @property
    def supports_web_search(self) -> bool:
        return self._primary.supports_web_search or self._fallback.supports_web_search

    def create(self, **kwargs: Any) -> Any:
        try:
            return self._primary.create(**kwargs)
        except UnsupportedOperationError:
            log.debug("fallback_create", reason="UnsupportedOperationError on primary")
            return self._fallback.create(**kwargs)

    def parse(self, **kwargs: Any) -> Any:
        try:
            return self._primary.parse(**kwargs)
        except UnsupportedOperationError:
            log.debug("fallback_parse", reason="UnsupportedOperationError on primary")
            return self._fallback.parse(**kwargs)

    def batch_create(self, requests: list[dict]) -> list[Any]:
        try:
            return self._primary.batch_create(requests)
        except UnsupportedOperationError:
            log.debug("fallback_batch_create", reason="UnsupportedOperationError on primary")
            return self._fallback.batch_create(requests)


# ---------------------------------------------------------------------------
# DisabledBackend
# ---------------------------------------------------------------------------


class DisabledBackend(MessagesBackend):
    """Raises DisabledError on every call — used when backend=disabled."""

    @property
    def supports_thinking(self) -> bool:
        return False

    @property
    def supports_batch(self) -> bool:
        return False

    @property
    def supports_web_search(self) -> bool:
        return False

    def create(self, **kwargs: Any) -> Any:
        raise DisabledError("Claude backend is disabled (backend=disabled)")

    def parse(self, **kwargs: Any) -> Any:
        raise DisabledError("Claude backend is disabled (backend=disabled)")

    def batch_create(self, requests: list[dict]) -> list[Any]:
        raise DisabledError("Claude backend is disabled (backend=disabled)")


# ---------------------------------------------------------------------------
# RoutingBackend — per-call model/capability router (TASK-0 D1)
# ---------------------------------------------------------------------------


def _has_web_search_tool(tools: list[dict] | None) -> bool:
    """Return True if *tools* contains the *server-side* web_search tool.

    Detection is by ``type`` (``web_search_20250305``), NOT by name. The
    decoupled-search path (TASK-0 D2a) gives the reasoning model a *client-side*
    custom tool also named ``web_search`` but with no ``type`` — the caller
    executes it on Foundry, so it must NOT force the reasoning call onto a
    web_search-capable backend. Only the server-side tool requires that capability.
    """
    if not tools:
        return False
    return any(str(t.get("type") or "").startswith("web_search") for t in tools)


class RoutingBackend(MessagesBackend):
    """Per-call capability router that dispatches to Vertex or Foundry.

    Constructed only when both Vertex and Foundry are configured.  On each
    ``create()``/``parse()`` call it inspects the model and the requested tools
    to determine which backend to use via ``select_backend()``.  This replaces
    the ad-hoc ``make_foundry_backend()`` swap logic in individual nodes.

    Backend instances are constructed lazily on first use so that a missing key
    on one provider does not fail the other.
    """

    def __init__(self) -> None:
        self._vertex: _VertexBackend | None = None
        self._foundry: _APIBackend | None = None
        self._vertex_error: str | None = None
        self._foundry_error: str | None = None

    # -- lazy construction --

    def _get_vertex(self) -> _VertexBackend:
        if self._vertex is None and self._vertex_error is None:
            try:
                from aido.auth import resolve_auth
                from aido.families import Family

                grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                self._vertex = make_vertex_backend(grant)
            except Exception as exc:  # noqa: BLE001
                self._vertex_error = str(exc)
        if self._vertex is None:
            raise RuntimeError(f"RoutingBackend: Vertex unavailable — {self._vertex_error}")
        return self._vertex

    def _get_foundry(self, model: str) -> _APIBackend:
        if self._foundry is None and self._foundry_error is None:
            try:
                from aido.auth import resolve_auth
                from aido.families import Family

                grant = resolve_auth(Family.CLAUDE, model=model, endpoint="messages")
                backend = make_foundry_backend(grant)
                if backend is None:
                    self._foundry_error = "Foundry env vars not set"
                else:
                    self._foundry = backend
            except Exception as exc:  # noqa: BLE001
                self._foundry_error = str(exc)
        if self._foundry is None:
            raise RuntimeError(f"RoutingBackend: Foundry unavailable — {self._foundry_error}")
        return self._foundry

    # -- routing --

    def _pick_backend(self, model: str, tools: list[dict] | None) -> tuple[MessagesBackend, str]:
        """Return (backend_instance, backend_name) for this call."""
        from aido.model_registry import (
            BackendModelMismatchError,
            select_backend,
        )

        capabilities: set[str] = set()
        if _has_web_search_tool(tools):
            capabilities.add("web_search")

        backend_name = select_backend(model, capabilities=capabilities)
        log.info("routing_backend_dispatch", model=model, backend=backend_name)

        if backend_name == "vertex":
            return self._get_vertex(), "vertex"
        if backend_name == "foundry":
            return self._get_foundry(model), "foundry"
        raise BackendModelMismatchError(
            f"RoutingBackend: unknown backend '{backend_name}' returned by select_backend"
        )

    @property
    def supports_thinking(self) -> bool:
        return True  # both Vertex and Foundry support thinking

    @property
    def supports_batch(self) -> bool:
        return False  # Vertex doesn't; only Foundry does — conservative default

    @property
    def supports_web_search(self) -> bool:
        # True if Foundry is reachable (it can route web_search there)
        foundry_key = os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1") or os.environ.get(
            "ANTHROPIC_FOUNDRY_API_KEY"
        )
        foundry_url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
        return bool(foundry_key and foundry_url)

    def option_spec(self, model: str) -> dict[str, OptionSpec]:
        # RoutingBackend dispatches to Vertex or Foundry (both support thinking).
        # Return the union spec — the most permissive set either sub-backend accepts.
        return {
            "thinking": OptionSpec(
                type=bool,
                default=False,
                description="Enable extended thinking (routed to a thinking-capable sub-backend)",
                required_capability="supports_thinking",
            ),
        }

    def create(
        self,
        *,
        model: str,
        messages: list[dict],
        system: str = "",
        max_tokens: int,
        thinking: dict | None = None,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> Any:
        # TASK-0 (T-03 / audit F-2): resolve the alias to a concrete id BEFORE
        # routing — `_pick_backend` calls `select_backend`, which requires a
        # concrete id and raises `BackendModelMismatchError` on a bare alias.
        # The chosen sub-backend re-resolves the (now concrete) id as a no-op.
        model = resolve_for_backend(model)
        backend, _ = self._pick_backend(model, tools)
        return backend.create(
            model=model,
            messages=messages,
            system=system,
            max_tokens=max_tokens,
            thinking=thinking,
            tools=tools,
            **kwargs,
        )

    def parse(
        self,
        *,
        model: str,
        messages: list[dict],
        response_format: type,
        system: str | None = None,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Any:
        # parse() does not use web_search tools — route purely on model.
        # TASK-0 (T-03): resolve alias → concrete before select_backend (F-2).
        model = resolve_for_backend(model)
        backend, _ = self._pick_backend(model, None)
        return backend.parse(
            model=model,
            messages=messages,
            response_format=response_format,
            system=system,
            max_tokens=max_tokens,
            **kwargs,
        )

    def batch_create(self, requests: list[dict]) -> list[Any]:
        raise UnsupportedOperationError("RoutingBackend does not support batch_create")


# Factory


def make_vertex_backend(
    grant: AuthGrant,
    *,
    project_id: str | None = None,
    region: str | None = None,
) -> _VertexBackend:
    """Construct the Vertex Messages transport from a resolver-produced grant."""
    return _VertexBackend(grant, project_id=project_id, region=region)


def make_bedrock_backend(grant: AuthGrant, *, region: str | None = None) -> _BedrockBackend:
    """Construct the Bedrock Messages transport from a resolver-produced grant."""
    return _BedrockBackend(grant, region=region)


def make_backend_introspection(backend_name: str) -> MessagesBackend:
    """Return a transport metadata shell without constructing a billable client."""
    if backend_name == "_APIBackend":
        backend = object.__new__(_APIBackend)
        backend._is_gateway = False
        backend._is_foundry = False
        return backend
    if backend_name == "_VertexBackend":
        return object.__new__(_VertexBackend)
    if backend_name == "_BedrockBackend":
        return object.__new__(_BedrockBackend)
    raise ValueError(f"Unsupported backend introspection target: {backend_name}")


def make_foundry_backend(grant: AuthGrant) -> _APIBackend | None:
    """Explicitly construct an _APIBackend pointed at the Foundry gateway.

    Bypasses make_backend() auto-detection so the Vertex env vars do not
    interfere. Returns None when Foundry env vars are not configured.

    This is the path used by `aido websearch` / `aido webfetch` (cmd_web.py)
    and explicitly selects the transport for the `web_search_20250305` server-side tool.

    Required env vars:
      - ANTHROPIC_FOUNDRY_API_KEY_1 (or ANTHROPIC_FOUNDRY_API_KEY as fallback)
      - ANTHROPIC_FOUNDRY_BASE_URL
    """
    foundry_url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
    if not foundry_url:
        log.debug(
            "foundry_backend_unavailable",
            has_key=bool(grant._consume(grant.route)._secret),
            has_url=bool(foundry_url),
        )
        return None
    log.info(
        "foundry_backend_constructed",
        msg="[backend] Explicit Foundry _APIBackend (web_search-capable)",
    )
    return _APIBackend(grant, base_url=foundry_url)


def bedrock_configured() -> bool:
    """Whether this environment can serve calls through Bedrock.

    Requires BOTH the explicit provider opt-in (``CLAUDE_CODE_USE_BEDROCK``) and a
    resolvable AWS credential chain. The flag alone is not enough — it is what authorizes
    the route, but without credentials every call would fail at the transport; and
    credentials alone must never select Bedrock, since a machine can have AWS access for
    unrelated reasons and inferring a metered route from ambient credentials is exactly
    what the auth policy forbids.
    """
    from aido.auth import bedrock_provider_enabled

    return bedrock_provider_enabled() and _aws_credentials_available()


def _make_cli_bridge() -> CLIBridgeBackend:
    """Construct the bridge from only the narrow composition-root capability."""
    from aido.dispatch import build_authorized_invoke, build_dispatcher
    from aido.families import Family

    return CLIBridgeBackend(build_authorized_invoke(build_dispatcher()), family=Family.CLAUDE)


def make_backend(config: BackendConfig | None = None) -> MessagesBackend:
    """Resolve and instantiate the correct MessagesBackend from config.

    Priority:
    1. AIDO_CLAUDE_BACKEND env var overrides config.backend
    2. config.backend value
    3. auto-detection order:
       a. Both Vertex + Foundry configured → RoutingBackend (per-call dispatch)
       b. ANTHROPIC_VERTEX_PROJECT_ID only → _VertexBackend
       c. Direct API key only (Foundry or otherwise) → _APIBackend
       d. CLAUDE_CODE_USE_BEDROCK + AWS credentials → _BedrockBackend
       e. Fallback → CLIBridgeBackend

    Bedrock is checked after the key-based transports so a machine configured for
    Vertex/Foundry keeps its existing selection. The CLI bridge remains the last fallback.

    When both Vertex (ANTHROPIC_VERTEX_PROJECT_ID) and Foundry
    (ANTHROPIC_FOUNDRY_API_KEY_1 + ANTHROPIC_FOUNDRY_BASE_URL) are configured
    and backend is ``api`` or ``auto``, a ``RoutingBackend`` is returned.  The
    router dispatches each call to the correct provider based on the model and
    any required capabilities (e.g. web_search → Foundry).

    Explicit backend overrides (``vertex``, ``cc_agent``, ``disabled``,
    ``api_with_cc_fallback``) and the AIDO_CLAUDE_BACKEND env var bypass the
    router entirely — behaviour is unchanged from before.
    """
    if config is None:
        config = BackendConfig()

    if config.api_key:
        from aido.auth import MeteredBillingHazardError

        raise MeteredBillingHazardError(
            "BackendConfig.api_key bypasses request-bound authorization and is forbidden"
        )

    backend_name = os.environ.get("AIDO_CLAUDE_BACKEND") or config.backend or "auto"

    direct_key = (
        config.api_key
        or os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1")
        or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")
    )
    vertex_project = os.environ.get("ANTHROPIC_VERTEX_PROJECT_ID")
    foundry_key = os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1") or os.environ.get(
        "ANTHROPIC_FOUNDRY_API_KEY"
    )
    foundry_url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
    both_configured = bool(vertex_project and foundry_key and foundry_url)

    def _selected(name: str, backend: MessagesBackend) -> MessagesBackend:
        log.info(
            "backend_selected",
            backend=name,
            requested=backend_name,
            web_search=backend.supports_web_search,
        )
        return backend

    match backend_name:
        case "api":
            if both_configured:
                log.info(
                    "api_backend_upgraded_to_router",
                    reason="Both Vertex and Foundry configured — RoutingBackend for per-call dispatch",
                )
                return _selected("RoutingBackend(api)", RoutingBackend())
            if vertex_project:
                log.info(
                    "api_backend_upgraded_to_vertex",
                    reason="ANTHROPIC_VERTEX_PROJECT_ID set — Vertex preferred over Foundry",
                )
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_VertexBackend(api-upgraded)",
                    make_vertex_backend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                    ),
                )
            if direct_key:
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_APIBackend",
                    _APIBackend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages"),
                        base_url=config.base_url,
                    ),
                )
            if bedrock_configured():
                log.info(
                    "api_backend_upgraded_to_bedrock",
                    reason="No direct key or Vertex project; CLAUDE_CODE_USE_BEDROCK + AWS creds present",
                )
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_BedrockBackend(api-upgraded)",
                    make_bedrock_backend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                    ),
                )
            from aido.auth import resolve_auth
            from aido.families import Family

            return _selected(
                "_APIBackend",
                _APIBackend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages"),
                    base_url=config.base_url,
                ),
            )
        case "vertex":
            from aido.auth import resolve_auth
            from aido.families import Family

            return _selected(
                "_VertexBackend",
                make_vertex_backend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                ),
            )
        case "bedrock":
            from aido.auth import resolve_auth
            from aido.families import Family

            return _selected(
                "_BedrockBackend",
                make_bedrock_backend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                ),
            )
        case "cc_agent":
            return _selected("CLIBridgeBackend", _make_cli_bridge())
        case "api_with_cc_fallback":
            if direct_key:
                from aido.auth import resolve_auth
                from aido.families import Family

                primary: MessagesBackend = _APIBackend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages"),
                    base_url=config.base_url,
                )
                primary_name = "_APIBackend"
            elif vertex_project:
                log.info(
                    "api_backend_upgraded_to_vertex", reason="no direct API key, Vertex project set"
                )
                from aido.auth import resolve_auth
                from aido.families import Family

                primary = make_vertex_backend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                )
                primary_name = "_VertexBackend(api-upgraded)"
            else:
                from aido.auth import resolve_auth
                from aido.families import Family

                primary = _APIBackend(
                    resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages"),
                    base_url=config.base_url,
                )
                primary_name = "_APIBackend"
            return _selected(
                f"FallbackBackend(primary={primary_name},fallback=CLIBridgeBackend)",
                FallbackBackend(primary=primary, fallback=_make_cli_bridge()),
            )
        case "disabled":
            return _selected("DisabledBackend", DisabledBackend())
        case "auto" | _:
            if both_configured:
                log.info("auto_backend_selected_router", reason="Vertex + Foundry both configured")
                return _selected("RoutingBackend(auto)", RoutingBackend())
            if vertex_project:
                log.info("auto_backend_selected_vertex", project_id=vertex_project)
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_VertexBackend(auto)",
                    make_vertex_backend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                    ),
                )
            if direct_key:
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_APIBackend(auto)",
                    _APIBackend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages"),
                        base_url=config.base_url,
                    ),
                )
            if bedrock_configured():
                log.info("auto_backend_selected_bedrock", region=_resolve_bedrock_region())
                from aido.auth import resolve_auth
                from aido.families import Family

                return _selected(
                    "_BedrockBackend(auto)",
                    make_bedrock_backend(
                        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages")
                    ),
                )
            return _selected("CLIBridgeBackend(auto)", _make_cli_bridge())


# pragma: no mutate end
