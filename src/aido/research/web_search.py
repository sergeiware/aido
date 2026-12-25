"""Decoupled web-search execution (TASK-0 D2a).

Lets a reasoning model that cannot proxy the server-side ``web_search_20250305``
tool (e.g. ``claude-opus-4-8`` on Vertex, or any Bedrock-served model — Bedrock's
tool allowlist has no web tool at all) still perform web search without degrading
the reasoning model:

  1. The reasoning model is given a *client-side* ``web_search`` custom tool
     (``WEB_SEARCH_CLIENT_TOOL`` below) instead of the server-side tool.
  2. When it calls that tool, ``execute_web_search()`` runs the actual search on
     whichever provider the machine profile's backend order resolves to
     (``web_search_backends``) and returns a text summary.
  3. The caller injects that summary back into the reasoning context as a
     ``tool_result``.

Which provider serves step 2 is entirely the registry's decision: Foundry where its
credentials exist, the web-search MCP server on metered API machines where
they do not. This module holds no provider knowledge.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from aido.web_search_backends import (
    FoundrySearchBackend,
    ModelNotSupportedError,
    WebSearchCallError,
    WebSearchUnavailableError,
    require_search_backend,
    resolve_search_backend,
)

if TYPE_CHECKING:
    from aido.research.backends import MessagesBackend

log = structlog.get_logger("aido.research.web_search")

# Client-side tool given to the reasoning model in decoupled mode. Note the
# absence of a ``type`` key: this is a normal custom tool the *caller* executes,
# not the server-side ``web_search_20250305`` tool. The shared name keeps the
# research system prompt's "web search" instructions valid.
WEB_SEARCH_CLIENT_TOOL: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Search the web for information on a topic or question. Returns a text "
        "summary of the most relevant results, including source URLs. Use this to "
        "discover current information and find pages worth fetching in full."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
        },
        "required": ["query"],
    },
}


def web_search_available() -> bool:
    """Return True when this machine profile resolves to a usable search backend.

    Used to decide whether decoupled web search is possible without paying the
    cost of running a search.
    """
    return resolve_search_backend() is not None


def web_search_backend_accepts_model() -> bool:
    """Return True when the resolved search backend has a model parameter.

    The MCP server's whole input schema is ``{query}`` — no model, engine, or
    effort. Callers consult this before choosing a search model so a configured
    default is never quietly discarded downstream; passing a model to a backend
    that has none is an error, not a no-op.
    """
    backend = resolve_search_backend()
    return backend is not None and backend.accepts_model


def execute_web_search(
    query: str,
    *,
    model: str | None = None,
    backend: MessagesBackend | None = None,
    max_tokens: int = 2048,
) -> str:
    """Execute a single web search and return a text summary.

    Args:
        query: the search query the reasoning model asked for.
        model: search model, for backends that have one. Must be None when the
            resolved backend takes no model (see
            :func:`web_search_backend_accepts_model`).
        backend: explicit Foundry messages backend (for testing); when given, the
            Foundry search path is used directly instead of profile resolution.
        max_tokens: accepted for call-site compatibility; the search sub-call's
            own cap is owned by the backend.

    Returns the search summary text, or a ``[web_search error] ...`` string on
    any failure. A failed search returns an error string rather than raising so
    the researcher's tool-use loop can continue instead of aborting the run — but
    it is never an empty success: an unreachable provider is reported as an error,
    which ``researcher._search_status`` classifies as ``error``.
    """
    del max_tokens  # the backend owns its own response cap

    if not query or not query.strip():
        return "[web_search error] empty query"

    try:
        search_backend = (
            FoundrySearchBackend(backend) if backend is not None else require_search_backend()
        )
        result = search_backend.search(query, model=model)
    except (WebSearchUnavailableError, WebSearchCallError, ModelNotSupportedError) as exc:
        log.warning("decoupled_web_search_failed", error=str(exc))
        return f"[web_search error] {exc}"

    text = result.as_text()
    return text or "[web_search] no results returned"
