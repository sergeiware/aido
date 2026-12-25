"""aido websearch and aido webfetch subcommands (TASK-0 T-04).

websearch: profile-resolved web search via the ``web_search_backends`` registry —
           Foundry's ``web_search_20250305`` tool where its credentials exist, the
           web-search MCP server on metered API machines where they do not.
webfetch:  Direct httpx URL fetch; optional summarization via Foundry.

``webfetch`` deliberately keeps its own client-side httpx fetch rather than moving to
the MCP server's ``get_url_summary``: that tool returns a model-written *summary*, and
substituting one for extracted source text would weaken every downstream citation and
provenance check (``provenance_validate``, ``CitationIntegrity``, the provenance ledger
all assume checkable source text). Client-side fetch needs no provider-side web tool
and works on every profile, so only *search* needed a new backend.
"""

from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import structlog

log = structlog.get_logger("aido.cmd_web")

_FOUNDRY_KEY_VARS = ("ANTHROPIC_FOUNDRY_API_KEY_1", "ANTHROPIC_FOUNDRY_API_KEY")


def _resolve_foundry_model() -> str:
    """Resolve the Foundry summarizer model from env overrides, translating to Foundry naming."""
    from aido.model_registry import foundry_model_name
    from aido.research.backends import _resolve_env_id, resolve_claude_model

    env_model = _resolve_env_id("haiku", "foundry") or _resolve_env_id("haiku", None)
    resolved = env_model if env_model is not None else resolve_claude_model("haiku")
    return foundry_model_name(resolved)


_RETRYABLE_STATUS_CODES = frozenset({403, 429, 500, 502, 503, 504, 529})
_RETRYABLE_MESSAGE_RE = re.compile(
    r"\b(?:403|429|500|502|503|504|529)\b|timeout|timed out|connection reset|rate.?limit",
    re.IGNORECASE,
)
DEFAULT_SUMMARIZE_RETRIES = 2


def summarize_backoff_schedule(retries: int, *, base_seconds: float = 1.0) -> tuple[float, ...]:
    """Return exponential backoff delays for ``retries`` summarizer retry attempts."""
    count = max(0, int(retries))
    return tuple(base_seconds * (2**step) for step in range(count))


def is_retryable_summarize_error(exc: Exception) -> bool:
    """Return True when ``exc`` indicates a transient 403/429/5xx or transport failure."""
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status in _RETRYABLE_STATUS_CODES
    return bool(_RETRYABLE_MESSAGE_RE.search(str(exc)))


def summarize_with_raw_fallback(
    raw_content: str,
    *,
    max_chars: int,
    summarize_fn: Callable[[str], str | None],
    url: str = "",
    backoff_schedule: Sequence[float] = (1.0, 2.0),
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, bool]:
    """Run ``summarize_fn`` with exponential backoff and fall back to truncated raw content.

    Returns ``(output_text, summarized)`` where ``summarized`` is True only when a non-empty
    summary was returned. Every fallback emits a structured ``summarize_fallback_raw`` warning.
    """
    raw = raw_content[:max_chars]
    delays = [0.0, *backoff_schedule]
    for attempt, delay in enumerate(delays):
        if delay > 0:
            log.warning(
                "summarize_retry_backoff",
                url=url,
                attempt=attempt,
                sleep_s=delay,
            )
            sleep_fn(delay)
        try:
            summary = summarize_fn(raw)
        except Exception as exc:  # noqa: BLE001 — raw content is the intentional fallback
            retryable = is_retryable_summarize_error(exc)
            if retryable and attempt < len(backoff_schedule):
                continue
            log.warning(
                "summarize_fallback_raw",
                url=url,
                attempts=attempt + 1,
                retryable=retryable,
                error=str(exc),
            )
            return raw, False
        if summary:
            return summary, True
        log.warning(
            "summarize_fallback_raw",
            url=url,
            attempts=attempt + 1,
            retryable=False,
            reason="empty_summary",
        )
        return raw, False
    return raw, False


def _resolve_foundry_key() -> str | None:
    for var in _FOUNDRY_KEY_VARS:
        val = os.environ.get(var)
        if val:
            return val
    return None


def _require_foundry_base_url() -> str:
    url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")
    if not url:
        print(
            "[Error] ANTHROPIC_FOUNDRY_BASE_URL is not set.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return url


def cmd_websearch(args: Any) -> None:
    """Search the web via the machine profile's resolved search backend.

    Backend selection is profile-driven (``web_search_backends``): Foundry where its
    credentials exist, the web-search MCP server on metered API machines where
    they do not. An unavailable backend or a failed call exits non-zero — never a
    silent empty result.
    """
    from aido.web_search_backends import (
        WebSearchCallError,
        WebSearchUnavailableError,
        require_search_backend,
    )

    query: str = args.query
    json_output: bool = getattr(args, "json", False)

    try:
        backend = require_search_backend()
    except WebSearchUnavailableError as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    log.debug("websearch_start", query=query, backend=backend.name)

    try:
        result = backend.search(query)
    except WebSearchCallError as exc:
        print(f"[Error] {backend.name} web search failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    if json_output:
        import json

        output = {
            "query": query,
            "backend": backend.name,
            "response": result.answer,
            "sources": result.sources,
        }
        print(json.dumps(output, indent=2))
    else:
        print(result.as_text() if result.answer or result.sources else "(No response)")


def cmd_webfetch(args: Any) -> None:
    """Fetch a URL via httpx. Summarizes large responses via Foundry unless --no-summarize."""
    import httpx

    url: str = args.url
    no_summarize: bool = getattr(args, "no_summarize", False)
    max_chars: int = getattr(args, "max_chars", 8000)

    if not url.startswith(("http://", "https://")):
        print(f"[Error] URL must start with http:// or https://: {url}", file=sys.stderr)
        raise SystemExit(1)

    log.debug("webfetch_start", url=url, no_summarize=no_summarize)

    try:
        response = httpx.get(url, follow_redirects=True, timeout=30)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        print(f"[Error] HTTP {exc.response.status_code} fetching {url}", file=sys.stderr)
        raise SystemExit(1) from None
    except httpx.HTTPError as exc:
        print(f"[Error] HTTP error fetching {url}: {exc}", file=sys.stderr)
        raise SystemExit(1) from None

    content = response.text

    if no_summarize or len(content) <= max_chars:
        print(content)
        return

    print(f"[info] Content is {len(content):,} chars — summarizing via Foundry...", file=sys.stderr)

    key = _resolve_foundry_key()
    base_url = os.environ.get("ANTHROPIC_FOUNDRY_BASE_URL")

    if not key or not base_url:
        print(
            "[Warning] Foundry keys not set — printing raw content (truncated to max_chars).",
            file=sys.stderr,
        )
        print(content[:max_chars])
        return

    from aido.auth import resolve_auth
    from aido.families import Family
    from aido.research.backends import make_foundry_backend

    retries = getattr(args, "summarize_retries", DEFAULT_SUMMARIZE_RETRIES)

    def _summarize_via_foundry(text: str) -> str | None:
        foundry_model = _resolve_foundry_model()
        grant = resolve_auth(Family.CLAUDE, model=foundry_model, endpoint="messages")
        backend = make_foundry_backend(grant)
        if backend is None:
            raise RuntimeError("Foundry backend became unavailable after authorization")
        summarize_response = backend.create(
            model=foundry_model,
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Summarize the following web page content clearly and completely:\n\n"
                        f"{text}"
                    ),
                }
            ],
            system="You are a web content summarizer. Provide a complete, accurate summary.",
            max_tokens=2048,
        )
        for block in getattr(summarize_response, "content", []):
            if getattr(block, "type", "") == "text":
                return getattr(block, "text", "")
        return None

    output, summarized = summarize_with_raw_fallback(
        content,
        max_chars=max_chars,
        summarize_fn=_summarize_via_foundry,
        url=url,
        backoff_schedule=summarize_backoff_schedule(retries),
        sleep_fn=time.sleep,
    )
    if not summarized:
        print(
            "[Warning] Summarization unavailable after retries -- printing raw content.",
            file=sys.stderr,
        )
    print(output)
