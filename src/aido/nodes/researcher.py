"""T-10: researcher_node — API tool-use loop with stop sequences (T-10 unified round).

Replaces the old claude_researcher_node for API-backend runs. Falls back to the
CC Agent style (_retry_claude_call) when the API backend is not available.

Stop conditions (fractal stopping — same logic at inner and outer loop):
  soft: model emits <RESEARCH_COMPLETE> or <RESEARCH_BLOCKED> stop sequence
  hard: round count reaches max_rounds → stop_reason=depth_limit

<research_status> block format emitted by the model at stop time:
  <research_status>
  stop_reason: satisfied|blocked|depth_limit|contradictory|out_of_scope
  confidence: 0.0-1.0
  coverage: 0.0-1.0
  remaining_gaps: what still needs research
  notes: additional context
  </research_status>
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import TYPE_CHECKING

import structlog

from aido.model_registry import BackendModelMismatchError, select_backend
from aido.prompts import load_prompt
from aido.research.backends import (
    BackendConfig,
    CLIBridgeBackend,
    UnsupportedOperationError,
    make_backend,
    resolve_claude_model,
)
from aido.research.web_search import (
    WEB_SEARCH_CLIENT_TOOL,
    execute_web_search,
    web_search_available,
    web_search_backend_accepts_model,
)

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.researcher")

# Stop sequences — model emits one of these when done
_STOP_SEQUENCES = ["<RESEARCH_COMPLETE>", "<RESEARCH_BLOCKED>"]

# TASK-0 T-04: extract URLs from a decoupled web_search summary string so they reach
# the provenance ledger (a decoupled search returns prose-with-inline-URLs, not structured
# result blocks). The char class stops at whitespace/closing brackets/quotes; trailing
# sentence punctuation (a URL ending a prose sentence) is stripped separately below.
_SUMMARY_URL_RE = re.compile(r"https?://[^\s)\]>\"'`]+")
_URL_TRAILING_PUNCT = ".,;:!?"

# Regex for parsing <research_status> block
_STATUS_RE = re.compile(r"<research_status>(.*?)</research_status>", re.DOTALL)
_FIELD_RE = re.compile(r"^(\w+):\s*(.+)$", re.MULTILINE)

# Tool definitions
_WEB_FETCH_TOOL = {
    "name": "web_fetch",
    "description": (
        "Fetch and extract clean text from a URL. Returns the page content as markdown. "
        "Use this to read a specific web page you already know the URL for."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to fetch"},
        },
        "required": ["url"],
    },
}

_WEB_SEARCH_TOOL = {"type": "web_search_20250305", "name": "web_search"}

_RESEARCHER_SYSTEM = """\
You are a meticulous research assistant with access to web search and web fetch tools.
Your task is to research the given topic thoroughly, gathering evidence, citations, and
diverse perspectives.

## Research Protocol
1. Begin with targeted searches to understand the landscape
2. Fetch specific pages that appear highly relevant
3. Cross-reference claims across multiple sources
4. Look for contrarian views, historical context, and adjacent-field insights
5. Continue until you have adequate coverage or reach a natural stopping point

## Stopping
When your research is sufficiently complete or you cannot proceed further, emit one of:
  <RESEARCH_COMPLETE>  — satisfied with coverage
  <RESEARCH_BLOCKED>   — genuinely cannot proceed (access issues, topic out of scope, etc.)

Immediately after the stop tag, provide a structured status block:
<research_status>
stop_reason: satisfied|blocked|depth_limit|contradictory|out_of_scope
confidence: 0.85
coverage: 0.80
remaining_gaps: Specific aspects that still need more research (or "none")
notes: Any important context about what you found or couldn't find
</research_status>

Then provide your complete research draft in full detail.
"""


def _parse_research_status(text: str, fallback_stop_reason: str = "depth_limit") -> dict:
    """Parse the <research_status> block from research output."""
    match = _STATUS_RE.search(text)
    if not match:
        return {
            "stop_reason": fallback_stop_reason,
            "confidence": 0.5,
            "coverage": 0.5,
            "remaining_gaps": "",
            "notes": "",
        }
    fields = dict(_FIELD_RE.findall(match.group(1)))
    try:
        confidence = float(fields.get("confidence", 0.5))
    except ValueError:
        confidence = 0.5
    try:
        coverage = float(fields.get("coverage", 0.5))
    except ValueError:
        coverage = 0.5
    return {
        "stop_reason": fields.get("stop_reason", fallback_stop_reason),
        "confidence": confidence,
        "coverage": coverage,
        "remaining_gaps": fields.get("remaining_gaps", ""),
        "notes": fields.get("notes", ""),
    }


def _extract_text_from_response(response) -> str:
    """Extract concatenated text blocks from an Anthropic API response."""
    parts = []
    for block in getattr(response, "content", []):
        if getattr(block, "type", "") == "text":
            parts.append(block.text)
    return "\n".join(parts)


def _count_server_tool_use_blocks(response) -> int:
    """Count server-side ``server_tool_use`` blocks in a response.

    Native server-side tools (e.g. ``web_search_20250305``) appear in the
    response as content blocks whose ``type`` starts with ``server_tool_use``.
    They do NOT trigger an ``api_stop_reason`` of ``"tool_use"`` because the
    API handled the call internally — so counting loop iterations alone
    misses native server-side retrieval. The silent-no-retrieval guard at
    the end of ``researcher_node`` adds this count to ``tool_use_rounds`` to
    detect the full retrieval-zero condition.

    Returns 0 for a None / malformed response. Resilient to SDK shape drift.
    """
    count = 0
    for block in getattr(response, "content", []) or []:
        btype = str(getattr(block, "type", "") or "")
        # Match "server_tool_use" exactly and any future "server_tool_use_*"
        # variant. Defensive against minor SDK naming evolution.
        if btype.startswith("server_tool_use"):
            count += 1
    return count


def _harvest_native_search_urls(response) -> list[dict]:
    """Extract source URLs/titles from native server-side web_search results.

    Native web_search (``web_search_20250305``) returns results as
    ``web_search_tool_result`` content blocks whose ``.content`` is a list of
    ``web_search_result`` items ({url, title, encrypted_content, page_age}).
    These never pass through ``_handle_tool_calls`` (only ``server_tool_use``
    blocks are *counted*), so their URLs were never harvested into the
    provenance/coverage substrate — yielding ``sources=0`` despite N native
    searches. The page text is encrypted (model-only), so we harvest url+title
    only; the surfaced-URL path (``provenance_fetch_node``) re-fetches readable
    text. Order-preserving + de-duped. Resilient to SDK shape drift / dict-or-
    object blocks; returns [] for None / malformed.
    """
    out: list[dict] = []
    seen: set[str] = set()
    for block in getattr(response, "content", []) or []:
        if str(getattr(block, "type", "") or "") != "web_search_tool_result":
            continue
        items = getattr(block, "content", None)
        if not isinstance(items, list):
            # An error result has content that is a single error object, not a list.
            continue
        for item in items:
            url = getattr(item, "url", None)
            if url is None and isinstance(item, dict):
                url = item.get("url")
            if not isinstance(url, str) or not url or url in seen:
                continue
            seen.add(url)
            title = getattr(item, "title", None)
            if title is None and isinstance(item, dict):
                title = item.get("title")
            out.append({"url": url, "title": title if isinstance(title, str) else ""})
    return out


def _fetch_status(record: dict | None) -> str:
    """Derive a web_fetch outcome label for the TASK-0 per-call log line."""
    if record is None or not record.get("extraction_ok"):
        return "error"
    return "ok" if record.get("char_count", 0) > 0 else "empty"


def _search_status(content: str) -> str:
    """Derive a web_search outcome label from the tool-result string.

    ``execute_web_search`` never raises — it returns ``[web_search error] ...`` on
    failure and ``[web_search] no results returned`` on an empty result set.
    """
    if content.startswith("[web_search error]"):
        return "error"
    if content.startswith("[web_search]"):
        return "empty"
    return "ok"


def _extract_summary_urls(content: str) -> list[dict]:
    """Extract ``{url, title}`` dicts from a decoupled web_search summary string.

    A decoupled ``web_search`` returns a prose summary with the source URLs inline
    (the search prompt mandates "Always include the source URLs you used"). These
    never appear as structured result blocks, so without this extraction their URLs
    never reach ``surfaced_search_urls`` → ``provenance_fetch_node`` → the ledger
    (TASK-0 Defect E). Order-preserving + de-duped. Title is unknown from prose, so
    empty (``provenance_fetch_node`` re-fetches the readable title anyway).
    """
    out: list[dict] = []
    seen: set[str] = set()
    for match in _SUMMARY_URL_RE.findall(content or ""):
        url = match.rstrip(_URL_TRAILING_PUNCT)
        if not url or url in seen:
            continue
        seen.add(url)
        out.append({"url": url, "title": ""})
    return out


def _handle_tool_calls(
    response,
    cfg_dict: dict,
    web_search_model: str | None = None,
    captures: list | None = None,
    stats: dict | None = None,
    surfaced: list | None = None,
) -> list[dict]:
    """Process tool_use blocks from API response, return tool_result messages.

    Handles two client-side tools:
    - ``web_fetch``: extracts clean text from a URL via the ExtractorChain.
    - ``web_search``: present only in *decoupled* mode (TASK-0 D2a). The
      reasoning model (e.g. opus-4-8 on Vertex) calls it; we execute the actual
      search on Foundry and inject the summary back.

    In *native* mode the server-side ``web_search_20250305`` results come back
    automatically as ``server_tool_use`` blocks (type != "tool_use"), so they
    are skipped here.

    TASK-0 T-02: when ``captures`` is provided, each ``web_fetch`` appends a
    fetched-source record (url + extracted text + metadata) to it. The list is
    owned by ``researcher_node`` and returned in state as ``fetched_sources``,
    the source substrate for claim→quote extraction (T-04) and critic injection
    (T-07). ``web_search`` results are *not* captured — they are search-surfaced,
    not fetched sources.

    TASK-0: every client-side retrieval call emits a structured
    ``retrieval_tool_call`` log line ``{tool, url|query, status, char_count,
    extractor, latency_ms}`` at this tool-loop boundary, and (when ``stats`` is
    provided) increments the per-run ``{fetches, searches, errors}`` counters so a
    run's retrieval activity is answerable from the logs alone.
    """
    results = []
    for block in getattr(response, "content", []):
        if getattr(block, "type", "") != "tool_use":
            continue
        tool_name = block.name
        tool_id = block.id

        if tool_name == "web_fetch":
            url = block.input.get("url", "")
            started = time.monotonic()
            content, record = _fetch_url_capture(url, cfg_dict)
            latency_ms = round((time.monotonic() - started) * 1000)
            if captures is not None and record is not None:
                captures.append(record)
            status = _fetch_status(record)
            log.info(
                "retrieval_tool_call",
                tool="web_fetch",
                url=url,
                status=status,
                char_count=(record or {}).get("char_count", 0),
                extractor=(record or {}).get("extractor_name", ""),
                latency_ms=latency_ms,
            )
            if stats is not None:
                stats["fetches"] = stats.get("fetches", 0) + 1
                if status == "error":
                    stats["errors"] = stats.get("errors", 0) + 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": content,
                }
            )
        elif tool_name == "web_search":
            # Decoupled web search: execute on Foundry, inject the summary back.
            query = block.input.get("query", "")
            started = time.monotonic()
            content = execute_web_search(query, model=web_search_model)
            latency_ms = round((time.monotonic() - started) * 1000)
            status = _search_status(content)
            # TASK-0 T-04: capture the summary's inline URLs so they reach the ledger.
            if surfaced is not None and status == "ok":
                surfaced.extend(_extract_summary_urls(content))
            log.info(
                "retrieval_tool_call",
                tool="web_search",
                query=query[:200],
                status=status,
                char_count=len(content),
                extractor="",
                latency_ms=latency_ms,
            )
            if stats is not None:
                stats["searches"] = stats.get("searches", 0) + 1
                if status == "error":
                    stats["errors"] = stats.get("errors", 0) + 1
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": content,
                }
            )

    return results


def _web_search_mode(backend, model_id: str) -> str:
    """Decide how the researcher should perform web search for *model_id*.

    Returns one of ``"native"``, ``"decoupled"``, or ``"none"`` (TASK-0 D2a):

    - ``native``: the default backend reports web_search support AND the registry
      confirms ``model_id`` is served by a web_search-capable backend. The
      reasoning model can use the server-side ``web_search_20250305`` tool directly.
    - ``decoupled``: the reasoning model cannot use server-side web_search (e.g.
      ``claude-opus-4-8`` is Vertex-only and Vertex cannot proxy the tool; Bedrock
      cannot proxy it for any model) but the machine profile resolves to a search
      backend that can execute searches on its behalf.
    - ``none``: neither path is available.
    """
    if backend.supports_web_search:
        try:
            select_backend(model_id, capabilities={"web_search"})
            return "native"
        except BackendModelMismatchError:
            # Backend can do web_search in general, but not for this model
            # (e.g. RoutingBackend + opus-4-8). Fall through to decoupled.
            pass
    return "decoupled" if web_search_available() else "none"


def _fetch_url(url: str, cfg_dict: dict) -> str:
    """Fetch and extract text from URL using the ExtractorChain."""
    content, _ = _fetch_url_capture(url, cfg_dict)
    return content


def _fetch_url_capture(url: str, cfg_dict: dict) -> tuple[str, dict | None]:
    """Fetch a URL and return (model-facing content, fetched-source record).

    The content string is what the researcher model sees (truncated to 50k, with
    error/placeholder text on failure). The record is a fetched-source entry for
    ``fetched_sources`` state (TASK-0 T-02): ``{url, title, char_count,
    extractor_name, text, extraction_ok, failure_reason}``. The record is None
    only when no URL was supplied (nothing to capture).
    """
    if not url:
        return "Error: no URL provided", None
    try:
        from aido.research.web_fetch import fetch_and_extract_doc

        web_fetch_raw = cfg_dict.get("web_fetch", {})
        result = fetch_and_extract_doc(url, web_fetch_raw)
        text = (result.text or "")[:50_000]
        record = {
            "url": url,
            "title": result.title,
            "char_count": len(text),
            "extractor_name": result.extractor_name,
            "text": text,
            "extraction_ok": result.extraction_ok,
            "failure_reason": result.failure_reason,
        }
        content = text or f"Could not extract content from {url}"
        return content, record
    except Exception as exc:  # noqa: BLE001
        log.warning("web_fetch_error", url=url, error=str(exc))
        record = {
            "url": url,
            "title": "",
            "char_count": 0,
            "extractor_name": "",
            "text": "",
            "extraction_ok": False,
            "failure_reason": str(exc),
        }
        return f"Error fetching {url}: {exc}", record


def _build_initial_messages(search_prompt: str, remaining_gaps: str) -> list[dict]:
    """Build the initial message list for the researcher loop."""
    content = search_prompt
    if remaining_gaps and remaining_gaps.strip() and remaining_gaps.strip().lower() != "none":
        content = (
            f"{search_prompt}\n\n"
            f"## Remaining Gaps from Previous Round\n"
            f"The previous round identified these gaps — prioritize them:\n{remaining_gaps}"
        )
    return [{"role": "user", "content": content}]


_MIN_COMPILED_CHARS = 1500


def _compile_draft(
    backend,
    model_id: str,
    messages: list[dict],
    narrations: list[str],
    timeout_s: int = 180,
) -> str:
    """Make a final compile-only API call to produce a real report from fetched content.

    Called when the research loop exits with only short inter-turn narrations as draft.
    The full conversation history (including all tool results) is passed so the model
    can compile from the actual fetched content.

    Uses a thread-based wall-clock timeout so TCP keepalives from gateway proxies
    cannot prevent the timeout from firing (httpx per-chunk timeout is defeated by
    keepalives; thread cancellation is not).
    """
    compile_messages = list(messages)
    if narrations:
        last_narration = narrations[-1]
        # Append the last narration as an assistant turn so the compile prompt reads naturally
        if not compile_messages or compile_messages[-1].get("role") != "assistant":
            compile_messages.append({"role": "assistant", "content": last_narration})
    compile_messages.append({"role": "user", "content": load_prompt("researcher_compile")})

    def _do_compile() -> str:
        compile_resp = backend.create(
            model=model_id,
            messages=compile_messages,
            system=_RESEARCHER_SYSTEM,
            max_tokens=8192,
            timeout=timeout_s,
            # No stop_sequences, no tools — compile only
        )
        return _extract_text_from_response(compile_resp) or ""

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_do_compile)
    compiled = ""
    try:
        compiled = future.result(timeout=timeout_s)
    except FuturesTimeoutError:
        log.warning("researcher_compile_wallclock_timeout", timeout_s=timeout_s)
    except Exception as exc:  # noqa: BLE001
        log.warning("researcher_compile_failed", error=str(exc))
    finally:
        # Don't block waiting for the HTTP request to finish — abandon it and move on.
        executor.shutdown(wait=False)

    if compiled and len(compiled.strip()) >= _MIN_COMPILED_CHARS:
        log.info("researcher_compile_ok", chars=len(compiled))
        return compiled
    if compiled:
        log.warning("researcher_compile_short", chars=len(compiled.strip()))

    return "\n\n".join(narrations)


def _is_apim_rate_limited(exc: Exception) -> bool:
    """Detect Foundry APIM 403 rate-limit errors.

    The API gateway returns HTTP 403 instead of 429 when rate-limited,
    with a message about 'public network access' being disabled. This is
    transient: a short breather before retrying is sufficient.
    """
    msg = str(exc).lower()
    return "403" in msg and (
        "apimanagement" in msg or "public network access" in msg or "apim" in msg
    )


# Backoff schedule for APIM rate-limit retries (seconds).
# Mirrors the quota_tracker circuit-breaker base (120s) but starts shorter
# since APIM rate limits are typically brief burst guards.
_APIM_BACKOFF_S = [60, 120]


def _research_via_cc_agent(state: ResearchState, cfg_dict: dict) -> dict:
    """CC Agent fallback: single call without tool use (TASK-0 compatibility)."""
    from aido.nodes.common import _retry_claude_call
    from aido.research_config import ResearchConfig

    cfg = ResearchConfig.from_dict(cfg_dict)
    search_prompt = (
        state.get("claude_search_prompt")
        or state.get("merged_search_prompt")
        or state.get("research_prompt", "")
    )
    remaining_gaps = (state.get("research_status_parsed") or {}).get("remaining_gaps", "")

    context = search_prompt
    if remaining_gaps and remaining_gaps.strip().lower() != "none":
        context = f"{search_prompt}\n\nFocus on these remaining gaps:\n{remaining_gaps}"

    resp = _retry_claude_call(
        cfg.claude_researcher.analysis_model,
        context,
        node_name="researcher_node",
        retries=cfg.retries.researcher,
        timeout_s=cfg.timeouts.claude_call_s,
    )
    draft = resp.content if resp.success else ""
    status = _parse_research_status(draft, "satisfied" if resp.success else "blocked")
    return {
        "researcher_draft": draft,
        "research_status_parsed": status,
        "claude_findings": draft,
    }


class _CCAgentFallbackNeeded(Exception):
    """Internal signal: researcher_node should use the CC Agent fallback."""


def _retrieval_mandate_text(min_calls: int, enabled: bool) -> str:
    """TASK-0 T-01/T-07: config-driven grounding mandate appended to the researcher
    system prompt (the hard floor). Returns '' when disabled or min_calls < 1 — the
    opt-out for pure-compile / no-retrieval passes (researcher.require_retrieval=false).
    """
    if not enabled or min_calls < 1:
        return ""
    return "\n" + load_prompt("retrieval_mandate", min_retrieval_calls=min_calls)


def _retrieval_corrective_text(min_calls: int) -> str:
    """TASK-0 T-02: escalating corrective injected into the system prompt on a
    self-heal retry after a zero-retrieval attempt."""
    return "\n" + load_prompt("retrieval_corrective", min_retrieval_calls=max(1, min_calls))


def researcher_node(state: ResearchState) -> dict:
    """T-10 researcher_node: API tool-use loop with stop sequences.

    In smoke mode, returns a stub without making API calls.
    When API backend is unavailable (CLIBridgeBackend), falls back to a
    single CC Agent call (TASK-0 compat).
    """
    if state.get("smoke_mode"):
        log.info("researcher_node_smoke", msg="smoke mode — returning stub")
        return {
            "researcher_draft": "[SMOKE] Research stub — no API calls made.",
            "research_status_parsed": {
                "stop_reason": "satisfied",
                "confidence": 1.0,
                "coverage": 1.0,
                "remaining_gaps": "none",
                "notes": "smoke mode stub",
            },
            "claude_findings": "[SMOKE] Research stub.",
        }

    cfg_dict = state.get("research_config") or {}
    researcher_raw = cfg_dict.get("researcher", {})
    max_rounds = int(researcher_raw.get("max_rounds", 10))
    effort = researcher_raw.get("effort", "high")
    model_list = researcher_raw.get("model", ["opus", "sonnet"])
    model_alias = model_list[0] if isinstance(model_list, list) else model_list
    model_id = resolve_claude_model(model_alias)

    backend_raw = cfg_dict.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    # CLIBridgeBackend: route immediately to CC subprocess — it has native web search
    # via CC built-in tools and doesn't use the API tool-use loop below.
    if isinstance(backend, CLIBridgeBackend):
        log.info(
            "researcher_node_cc_agent", msg="CLIBridgeBackend detected — using CC subprocess path"
        )
        return _research_via_cc_agent(state, cfg_dict)

    # Web-search mode (TASK-0 D2a — decouple search execution from reasoning):
    #   "native"    — the default backend can run the server-side web_search tool
    #                 for the reasoning model directly (e.g. a Foundry-served
    #                 model on a Foundry backend). Reasoning + search share one call.
    #   "decoupled" — the reasoning model cannot proxy web_search (e.g. opus-4-8 on
    #                 Vertex) but the profile resolves to a search backend. The model
    #                 reasons on its own backend; each web_search tool call is delegated
    #                 to that backend and the results injected back.
    #   "none"      — no web search available; researcher runs with web_fetch only.
    #
    # The search model is resolved only when the resolved search backend actually has
    # one. The MCP backend's input schema is {query} only, so a configured
    # `web_search_model` cannot be honoured there and passing it would raise rather
    # than be silently ignored — leave it None and log that.
    web_search_mode = _web_search_mode(backend, model_id)
    web_search_model = (
        resolve_claude_model(researcher_raw.get("web_search_model", "haiku"), provider="foundry")
        if web_search_mode == "decoupled" and web_search_backend_accepts_model()
        else None
    )
    log.info(
        "researcher_web_search_mode",
        mode=web_search_mode,
        reasoning_model=model_id,
        search_model=web_search_model,
        default_backend=type(backend).__name__,
    )

    search_prompt = (
        state.get("claude_search_prompt")
        or state.get("merged_search_prompt")
        or state.get("research_prompt", "")
    )
    remaining_gaps = (state.get("research_status_parsed") or {}).get("remaining_gaps", "")

    # Select tools based on the resolved web-search mode.
    tools: list[dict] | None
    if web_search_mode == "native":
        tools = [_WEB_SEARCH_TOOL, _WEB_FETCH_TOOL]
    elif web_search_mode == "decoupled":
        tools = [WEB_SEARCH_CLIENT_TOOL, _WEB_FETCH_TOOL]
    else:
        tools = [_WEB_FETCH_TOOL]

    # Map effort -> thinking dict
    effort_levels = {"low": "low", "medium": "medium", "high": "high", "max": "max"}
    thinking_effort = effort_levels.get(effort, "high")

    # TASK-0: retrieval contract + self-heal knobs (all config-driven).
    research_cfg = cfg_dict.get("researcher", {}) if isinstance(cfg_dict, dict) else {}
    require_retrieval = bool(research_cfg.get("require_retrieval", True))
    min_retrieval_calls = int(research_cfg.get("min_retrieval_calls", 1))
    max_retrieval_retries = int(research_cfg.get("max_retrieval_retries", 2))
    mandate_enabled = bool(research_cfg.get("retrieval_mandate_enabled", True))
    # T-03: the zero-retrieval guard fires whenever ANY retrieval tool was offered
    # (web_fetch included), not only native web_search. The pre-TASK-0 guard keyed
    # on a type-prefixed "web_search" tool, which silently skipped decoupled mode
    # (client tool, no "type") and web_fetch-only mode entirely.
    retrieval_tool_offered = bool(tools)

    base_system = _RESEARCHER_SYSTEM + _retrieval_mandate_text(min_retrieval_calls, mandate_enabled)

    def _run_attempt(system_prompt: str) -> dict:
        """Run one full retrieval attempt: APIM-backoff loop + tool-use loop + draft
        compile. Returns the attempt result. Raises _CCAgentFallbackNeeded to signal
        researcher_node to use the CC Agent fallback (API unsupported / terminal error).
        """
        stop_reason = "depth_limit"
        all_text_parts: list[str] = []
        fetched_sources: list[dict] = []
        retrieval_stats: dict[str, int] = {"fetches": 0, "searches": 0, "errors": 0}
        tool_use_rounds = 0
        server_tool_use_blocks = 0
        native_search_urls: list[dict] = []
        decoupled_surfaced_urls: list[dict] = []
        round_num = 0
        messages: list[dict] = []

        for apim_attempt, backoff_s in enumerate([0] + list(_APIM_BACKOFF_S)):
            if backoff_s:
                log.warning(
                    "researcher_apim_rate_limit_backoff",
                    attempt=apim_attempt,
                    sleep_s=backoff_s,
                )
                time.sleep(backoff_s)

            # Reset per-attempt state so each retry starts a clean loop.
            messages = _build_initial_messages(search_prompt, remaining_gaps)
            all_text_parts = []
            fetched_sources = []
            retrieval_stats = {"fetches": 0, "searches": 0, "errors": 0}
            tool_use_rounds = 0
            server_tool_use_blocks = 0
            native_search_urls = []
            decoupled_surfaced_urls = []
            _apim_hit = False

            try:
                for _ in range(max_rounds):
                    response = backend.create(
                        model=model_id,
                        messages=messages,
                        system=system_prompt,
                        max_tokens=8192,
                        stop_sequences=_STOP_SEQUENCES,
                        tools=tools,
                        thinking={"type": "enabled", "budget_tokens": 8000}
                        if backend.supports_thinking and thinking_effort in ("high", "max")
                        else None,
                    )

                    text_content = _extract_text_from_response(response)
                    if text_content:
                        all_text_parts.append(text_content)

                    server_tool_use_blocks += _count_server_tool_use_blocks(response)
                    native_search_urls.extend(_harvest_native_search_urls(response))

                    api_stop_reason = getattr(response, "stop_reason", "end_turn")

                    if api_stop_reason == "stop_sequence":
                        stop_seq = getattr(response, "stop_sequence", "")
                        if stop_seq and "BLOCKED" in stop_seq:
                            stop_reason = "blocked"
                        else:
                            stop_reason = "satisfied"
                        break

                    if api_stop_reason == "end_turn":
                        stop_reason = "satisfied"
                        break

                    if api_stop_reason == "tool_use":
                        tool_use_rounds += 1
                        tool_results = _handle_tool_calls(
                            response,
                            cfg_dict,
                            web_search_model,
                            captures=fetched_sources,
                            stats=retrieval_stats,
                            surfaced=decoupled_surfaced_urls,
                        )
                        if tool_results:
                            messages = messages + [
                                {"role": "assistant", "content": response.content},
                                {"role": "user", "content": tool_results},
                            ]
                        else:
                            messages = messages + [
                                {"role": "assistant", "content": response.content},
                            ]
                        continue

                    # max_tokens or other stop — treat as partial
                    break

            except UnsupportedOperationError:
                log.warning("researcher_node_api_unsupported", fallback="cc_agent")
                raise _CCAgentFallbackNeeded from None
            except Exception as exc:  # noqa: BLE001
                if _is_apim_rate_limited(exc) and apim_attempt < len(_APIM_BACKOFF_S):
                    log.warning(
                        "researcher_apim_rate_limited", attempt=apim_attempt, error=str(exc)
                    )
                    _apim_hit = True
                else:
                    log.error("researcher_node_error", error=str(exc))
                    raise _CCAgentFallbackNeeded from None

            if not _apim_hit:
                break  # successful run — exit APIM retry loop

        draft = "\n\n".join(all_text_parts)

        # The stop-sequence protocol instructs the model to emit the full draft AFTER
        # <RESEARCH_COMPLETE>, but the Anthropic API stops AT the stop sequence — so the
        # draft is never received. When all_text_parts contains only short inter-turn
        # narrations, run a dedicated compile call over the full conversation history.
        if len(draft.strip()) < _MIN_COMPILED_CHARS:
            timeouts_raw = cfg_dict.get("timeouts", {})
            compile_timeout_s = int(timeouts_raw.get("compile_call_s", 0)) or int(
                timeouts_raw.get("claude_call_s", 180)
            )
            draft = _compile_draft(
                backend, model_id, messages, all_text_parts, timeout_s=compile_timeout_s
            )

        # TASK-0: fold native server-side web_search calls (counted separately as
        # server_tool_use blocks — they never pass through _handle_tool_calls) into
        # the run's search total so the summary covers both native and decoupled modes.
        retrieval_stats["searches"] += server_tool_use_blocks

        # TASK-0 + TASK-0 T-04: de-dupe surfaced search URLs (order-preserving).
        # Native harvest (server-side result blocks) and decoupled harvest (URLs pulled
        # from the web_search summary prose) converge on ONE channel — surfaced_search_urls.
        _seen_urls: set[str] = set()
        surfaced_search_urls = [
            e
            for e in [*native_search_urls, *decoupled_surfaced_urls]
            if e.get("url") and not (e["url"] in _seen_urls or _seen_urls.add(e["url"]))
        ]

        return {
            "draft": draft,
            "tool_use_rounds": tool_use_rounds,
            "server_tool_use_blocks": server_tool_use_blocks,
            "stop_reason": stop_reason,
            "fetched_sources": fetched_sources,
            "surfaced_search_urls": surfaced_search_urls,
            "retrieval_stats": retrieval_stats,
            "rounds_used": round_num + 1,
        }

    # TASK-0 D1(b)/D2(a): bounded in-node self-heal. On a zero-retrieval attempt
    # (model exited satisfied without using the offered retrieval tools), re-run with
    # an escalating corrective directive. Recover if a later attempt retrieves; fail
    # loud only after the retries are exhausted (parity with the pre-self-heal guard).
    # Opt-out: researcher.require_retrieval=false (pure-compile / training-data passes).
    system_prompt = base_system
    result: dict = {}
    selfheal_attempt = 0
    try:
        for selfheal_attempt in range(max_retrieval_retries + 1):
            result = _run_attempt(system_prompt)
            total_retrieval = result["tool_use_rounds"] + result["server_tool_use_blocks"]
            zero_retrieval = (
                require_retrieval
                and retrieval_tool_offered
                and total_retrieval == 0
                and result["stop_reason"] in ("satisfied", "depth_limit")
            )
            if not zero_retrieval:
                break

            if selfheal_attempt < max_retrieval_retries:
                log.warning(
                    "researcher_selfheal_attempt",
                    msg=(
                        "[researcher] zero retrieval detected — self-heal retry "
                        f"{selfheal_attempt + 1}/{max_retrieval_retries} with an "
                        "escalated retrieval directive"
                    ),
                    attempt=selfheal_attempt + 1,
                    max_retries=max_retrieval_retries,
                    web_search_mode=web_search_mode,
                )
                system_prompt = base_system + _retrieval_corrective_text(min_retrieval_calls)
                continue

            # Retries exhausted — fail loud (TASK-0: recovery attempted first).
            log.error(
                "researcher_selfheal_exhausted",
                msg=(
                    "[researcher] FATAL: zero retrieval after self-heal retries — "
                    "training-data-only synthesis, useless for refine/gap-closure."
                ),
                web_search_mode=web_search_mode,
                self_heal_attempts=selfheal_attempt + 1,
                stop_reason=result["stop_reason"],
            )
            raise SystemExit(
                "\n[researcher] FATAL: silent-no-retrieval condition not recovered.\n"
                f"  Retrieval tools were offered (mode={web_search_mode}) but the model\n"
                f"  exited with stop_reason='{result['stop_reason']}' and ZERO retrieval\n"
                f"  across {selfheal_attempt + 1} self-heal attempt(s):\n"
                f"    tool_use_rounds:         {result['tool_use_rounds']}\n"
                f"    server_tool_use_blocks:  {result['server_tool_use_blocks']}\n"
                "\n"
                "  This produces training-data-only synthesis — useless for refine /\n"
                "  gap-closure runs. Likely causes:\n"
                "    - Steering prompt insufficiently demanding even after escalation\n"
                "    - Prior report context dominated the input (cached) -> model 'satisfied'\n"
                "    - Backend routing did not actually reach a web_search-capable provider\n"
                "\n"
                "  Recovery:\n"
                "    1. Strengthen the steering prompt (require N tool calls per\n"
                "       sub-question; forbid 'satisfied' exits without retrieval).\n"
                "    2. Raise researcher.max_retrieval_retries / min_retrieval_calls.\n"
                "    3. Opt out (NOT recommended): researcher.require_retrieval=false\n"
                "       when training-data synthesis is genuinely intended.\n"
            )
    except _CCAgentFallbackNeeded:
        return _research_via_cc_agent(state, cfg_dict)

    draft = result["draft"]
    tool_use_rounds = result["tool_use_rounds"]
    server_tool_use_blocks = result["server_tool_use_blocks"]
    stop_reason = result["stop_reason"]
    fetched_sources = result["fetched_sources"]
    surfaced_search_urls = result.get("surfaced_search_urls", [])
    retrieval_stats = result.get("retrieval_stats", {"fetches": 0, "searches": 0, "errors": 0})
    total_retrieval = tool_use_rounds + server_tool_use_blocks

    if selfheal_attempt > 0 and total_retrieval > 0:
        log.info(
            "researcher_selfheal_recovered",
            msg=f"[researcher] self-heal recovered retrieval after {selfheal_attempt + 1} attempts",
            attempts=selfheal_attempt + 1,
            tool_use_rounds=tool_use_rounds,
            server_tool_use_blocks=server_tool_use_blocks,
        )

    status = _parse_research_status(draft, stop_reason)

    log.info(
        "researcher_node_complete",
        stop_reason=status["stop_reason"],
        confidence=status["confidence"],
        coverage=status["coverage"],
        rounds_used=result["rounds_used"],
        max_rounds=max_rounds,
        tool_use_rounds=tool_use_rounds,
        server_tool_use_blocks=server_tool_use_blocks,
        self_heal_attempts=selfheal_attempt + 1,
    )

    # TASK-0: per-run retrieval summary — "did this run actually retrieve anything?"
    # answerable from the log alone. Mirrors the per-call retrieval_tool_call lines.
    log.info(
        "researcher_retrieval_summary",
        fetches=retrieval_stats.get("fetches", 0),
        searches=retrieval_stats.get("searches", 0),
        errors=retrieval_stats.get("errors", 0),
    )

    # TASK-0: make native-search harvesting legible — distinguishes "native
    # searches harvested: N" from a genuine zero-retrieval failure,
    # which previously looked identical (surfaced=0) in the logs.
    log.info("native_search_harvested", urls=len(surfaced_search_urls))

    return {
        "researcher_draft": draft,
        "research_status_parsed": status,
        "claude_findings": draft,  # backward compat with commit_report_node
        "fetched_sources": fetched_sources,  # TASK-0 T-02: provenance substrate
        "surfaced_search_urls": surfaced_search_urls,  # TASK-0: native web_search URLs
        "retrieval_stats": retrieval_stats,  # TASK-0: per-run retrieval counters
    }
