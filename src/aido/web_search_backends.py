"""Web-search backend registry — profile-ordered, availability-gated.

Every web search in aido resolves through :func:`resolve_search_backend`, which picks
the first *available* entry in the calling machine profile's ordered list. Selection is
driven by ``machine_profile.detect_profile()``; no call site inspects a host string or
an env var to decide which provider to use.

Entries:

- ``foundry`` — the pre-existing Claude/Foundry path (``web_search_20250305`` server
  tool executed by the Foundry gateway during a small-model sub-call). Unchanged.
- ``mcp`` — a configured MCP server exposing a ``web_search`` tool.

The metered API profile can use MCP when Foundry is unavailable and an MCP URL
is configured. Foundry remains the first choice for every profile.

Scope note: this is the *search* half of that issue's ``WebBackend``
registry. ``summarize`` is deliberately absent — ``aido webfetch``'s summarizer and the
research graph's ``fetch_and_extract_doc`` path both work as-is on every profile, and
folding them in would mean landing TASK-0's still-pending D-2..D-6 decisions here.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from aido.machine_profile import ProfileName, detect_profile
from aido.provider_config import METERED_API_ROUTE

if TYPE_CHECKING:
    from aido.research.backends import MessagesBackend

log = structlog.get_logger("aido.web_search_backends")

MCP_SEARCH_URL_ENV = "AIDO_MCP_SEARCH_URL"
_MCP_SEARCH_TIMEOUT_VAR = "AIDO_MCP_SEARCH_TIMEOUT_S"
_MCP_SEARCH_DEFAULT_TIMEOUT_S = 60.0


def _resolve_foundry_search_model() -> str:
    """Resolve the default Foundry web-search model from env overrides with Foundry translation."""
    from aido.model_registry import foundry_model_name
    from aido.research.backends import _resolve_env_id, resolve_claude_model

    env_model = _resolve_env_id("haiku", "foundry") or _resolve_env_id("haiku", None)
    resolved = env_model if env_model is not None else resolve_claude_model("haiku")
    return foundry_model_name(resolved)


_FOUNDRY_SEARCH_SYSTEM = (
    "You are a web research assistant. Search the web for information about the "
    "user's query and provide a clear, structured summary of what you find. "
    "Always include the source URLs you used. "
    "Preserve verbatim any exact technical identifiers you find — environment-"
    "variable names, config keys, API field/attribute names, package names, CLI "
    "flags, and version/schema numbers (e.g. CLAUDE_CODE_ENABLE_TELEMETRY, "
    "gen_ai.usage.cache_read.input_tokens, gen-ai/1.42.0). Do not generalize them "
    "into prose; quote the literal tokens next to the URL they came from."
)

_WEB_SEARCH_SERVER_TOOL: dict = {"type": "web_search_20250305", "name": "web_search"}


class WebSearchUnavailableError(Exception):
    """No search backend is available for this machine profile.

    Distinct from :class:`WebSearchCallError`: nothing was even attempted. Raised
    instead of returning an empty result so an off-network run fails loudly.
    """


class WebSearchCallError(Exception):
    """A search backend was available but its call failed."""


class ModelNotSupportedError(Exception):
    """A model was requested from a backend that has no model parameter."""


@dataclass
class SearchResult:
    """Uniform return type for every backend's ``search()``."""

    answer: str
    sources: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        """Render as the text a reasoning model receives as a ``tool_result``.

        Sources are appended as a plain list so their URLs stay extractable by
        ``researcher._extract_summary_urls`` and reach the provenance ledger. A
        backend that embeds its URLs in ``answer`` (Foundry) returns no separate
        sources, so its text is unchanged by this rendering.
        """
        if not self.sources:
            return self.answer
        listed = "\n".join(f"- {url}" for url in self.sources)
        return f"{self.answer}\n\nSources:\n{listed}"


class SearchBackend(ABC):
    """One web-search provider."""

    #: Registry key, and the name reported in logs.
    name: str

    #: Whether ``search()`` honours a ``model`` argument. False when the provider
    #: exposes no model choice at all — passing one is then a caller error, never
    #: something to silently discard.
    accepts_model: bool = True

    @abstractmethod
    def available(self) -> bool:
        """Whether this backend can be called, checked without a network call."""

    @abstractmethod
    def search(self, query: str, *, model: str | None = None) -> SearchResult:
        """Run one search. Raises :class:`WebSearchCallError` on failure."""


class FoundrySearchBackend(SearchBackend):
    """Claude via the Foundry gateway, using the server-side web_search tool."""

    name = "foundry"

    def __init__(self, messages_backend: MessagesBackend | None = None) -> None:
        self._messages_backend = messages_backend

    def available(self) -> bool:
        if self._messages_backend is not None:
            return True
        key = os.environ.get("ANTHROPIC_FOUNDRY_API_KEY_1") or os.environ.get(
            "ANTHROPIC_FOUNDRY_API_KEY"
        )
        return bool(key and os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL"))

    def search(self, query: str, *, model: str | None = None) -> SearchResult:
        from aido.model_registry import BackendModelMismatchError, select_backend

        search_model = model or _resolve_foundry_search_model()

        # Fail fast at the registry level before spending a call: confirm some
        # backend serves this model *and* supports web_search.
        try:
            select_backend(search_model, capabilities={"web_search"})
        except BackendModelMismatchError as exc:
            raise WebSearchCallError(str(exc)) from exc

        messages_backend = self._messages_backend or self._make_messages_backend(search_model)

        log.info("foundry_search", query=query[:120], model=search_model)
        try:
            response = messages_backend.create(
                model=search_model,
                messages=[{"role": "user", "content": query}],
                system=_FOUNDRY_SEARCH_SYSTEM,
                max_tokens=2048,
                tools=[_WEB_SEARCH_SERVER_TOOL],
            )
        except Exception as exc:
            raise WebSearchCallError(str(exc)) from exc

        parts = [
            getattr(block, "text", "")
            for block in getattr(response, "content", [])
            if getattr(block, "type", "") == "text"
        ]
        return SearchResult(answer="\n".join(p for p in parts if p))

    @staticmethod
    def _make_messages_backend(search_model: str) -> MessagesBackend:
        from aido.auth import resolve_auth
        from aido.families import Family
        from aido.research.backends import make_foundry_backend

        grant = resolve_auth(Family.CLAUDE, model=search_model, endpoint="messages")
        backend = make_foundry_backend(grant)
        if backend is None:
            raise WebSearchCallError(
                "Foundry backend not configured (set ANTHROPIC_FOUNDRY_API_KEY_1 and "
                "ANTHROPIC_FOUNDRY_BASE_URL)"
            )
        return backend


class McpSearchBackend(SearchBackend):
    """Stateless MCP web search using a configured URL and a query-only tool."""

    name = "mcp"
    accepts_model = False

    def available(self) -> bool:
        return self.url() is not None

    def search(self, query: str, *, model: str | None = None) -> SearchResult:
        from aido.mcp_web_search import McpError, call_mcp_tool, result_text

        if model is not None:
            raise ModelNotSupportedError(
                f"the {self.name} web-search backend takes no model — the MCP "
                f"server's input schema is {{query}} only, so {model!r} cannot be "
                f"honoured. Drop the model, or select a backend that has one."
            )

        url = self.url()
        if url is None:
            raise WebSearchCallError(f"Set {MCP_SEARCH_URL_ENV} to enable MCP web search")
        log.info("mcp_search", query=query[:120])
        try:
            result = call_mcp_tool(url, "web_search", {"query": query}, timeout=self.timeout())
        except McpError as exc:
            raise WebSearchCallError(str(exc)) from exc

        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            sources = structured.get("Sources")
            return SearchResult(
                answer=str(structured.get("Summary", "")),
                sources=[str(s) for s in sources] if isinstance(sources, list) else [],
            )
        return SearchResult(answer=result_text(result))

    @staticmethod
    def url() -> str | None:
        return os.environ.get(MCP_SEARCH_URL_ENV, "").strip() or None

    @staticmethod
    def timeout() -> float:
        raw = os.environ.get(_MCP_SEARCH_TIMEOUT_VAR)
        if not raw:
            return _MCP_SEARCH_DEFAULT_TIMEOUT_S
        try:
            return float(raw)
        except ValueError:
            log.warning("mcp_search_bad_timeout", using=_MCP_SEARCH_DEFAULT_TIMEOUT_S)
            return _MCP_SEARCH_DEFAULT_TIMEOUT_S


#: Per-profile backend order. ``mcp`` is reachable only from the metered API profile, and
#: ``foundry`` stays first everywhere, so a Foundry-configured machine of any profile
#: behaves exactly as it did before this registry existed.
_PROFILE_BACKEND_ORDER: dict[ProfileName, tuple[str, ...]] = {
    "personal-cli": ("foundry",),
    METERED_API_ROUTE: ("foundry", "mcp"),
    "unknown": ("foundry",),
}

_BACKEND_FACTORIES = {
    "foundry": FoundrySearchBackend,
    "mcp": McpSearchBackend,
}


def backend_order(profile: ProfileName) -> tuple[str, ...]:
    """Return the ordered backend names for *profile*."""
    return _PROFILE_BACKEND_ORDER.get(profile, _PROFILE_BACKEND_ORDER["unknown"])


def resolve_search_backend(profile: ProfileName | None = None) -> SearchBackend | None:
    """Return the first available search backend for *profile*, or None.

    *profile* defaults to ``machine_profile.detect_profile()``.
    """
    resolved = profile or detect_profile()
    for name in backend_order(resolved):
        backend = _BACKEND_FACTORIES[name]()
        if backend.available():
            log.debug("search_backend_selected", backend=name, profile=resolved)
            return backend
        log.debug("search_backend_skipped", backend=name, profile=resolved)
    return None


def require_search_backend(profile: ProfileName | None = None) -> SearchBackend:
    """Like :func:`resolve_search_backend` but raises when nothing is available."""
    backend = resolve_search_backend(profile)
    if backend is None:
        resolved = profile or detect_profile()
        raise WebSearchUnavailableError(
            f"No web-search backend is configured on profile {resolved!r} "
            f"(tried: {', '.join(backend_order(resolved))}). "
            f"foundry: not configured — needs ANTHROPIC_FOUNDRY_API_KEY_1 "
            f"(or ANTHROPIC_FOUNDRY_API_KEY) + ANTHROPIC_FOUNDRY_BASE_URL. "
            f"mcp: set {MCP_SEARCH_URL_ENV} on a {METERED_API_ROUTE} profile."
        )
    return backend
