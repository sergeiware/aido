"""Shared utilities and helpers used across node modules."""

from __future__ import annotations

import os
import re
import subprocess

import structlog

import aido.cli_backends as _backends
import aido.research_config as _research_config
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn, make_family_caller
from aido.prompts import load_prompt
from aido.research_config import ResearchConfig
from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.common")


def _extract_jira_section(description: str, heading: str) -> str:
    """Extract a section from a structured Jira description by heading.

    Looks for **heading:** or ## heading patterns and returns content up to the
    next section header. Returns empty string if not found.
    """
    if not description:
        return ""

    # Try **Heading:** pattern (bold inline)
    pattern = rf"\*\*{re.escape(heading)}(?::?\s*)\*\*\s*(.*?)(?=\n\*\*[A-Z]|\n##\s|\Z)"
    match = re.search(pattern, description, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Try ## Heading pattern (markdown header)
    pattern = rf"##\s*{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)"
    match = re.search(pattern, description, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    return ""


def _extract_verification_commands(description: str) -> list[str]:
    """Extract shell commands from the Verification section of a Jira description.

    Skips markdown code fences, blank lines, and non-command text.
    """
    section = _extract_jira_section(description, "Verification")
    if not section:
        return []

    commands = []
    in_code_block = False
    for line in section.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block and stripped:
            commands.append(stripped)
        elif not in_code_block and stripped.startswith("- `") and stripped.endswith("`"):
            # Handle inline code in list items: - `cargo test`
            cmd = stripped[3:-1]
            if cmd:
                commands.append(cmd)
    return commands


# --- Jira parent status management ---


def _sync_parent_status(
    jira_key: str, child_target_status: str, *, invoke: AuthorizedInvoke
) -> None:
    """Sync parent issue status when a child transitions.

    Rules:
    - Child -> In Progress: move parent to In Progress if parent is To Do
    - Child -> Done: move parent to Done only if ALL sibling children are Done
    """
    # Step 1: Get parent key and its current status
    parent_resp = call_turn(
        invoke,
        f"Use mcp__mcp-atlassian__jira_get_issue to read issue {jira_key} "
        f"with fields='parent'. If the issue has a parent, return ONLY the parent's "
        f"issue key (e.g., 'PROJ-1'). If no parent, return 'none'.",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=2,
        allowed_tools=["mcp__mcp-atlassian__jira_get_issue"],
    )
    if not parent_resp.success:
        return

    parent_key = parent_resp.content.strip()
    if not parent_key or parent_key.lower() == "none":
        return

    if child_target_status == "In Progress":
        # Move parent to In Progress if it's still in To Do
        call_turn(
            invoke,
            f"Use mcp__mcp-atlassian__jira_get_issue to read issue {parent_key} "
            f"with fields='status'. If the status is 'To Do', then: "
            f"1. Use mcp__mcp-atlassian__jira_get_transitions to get transitions for {parent_key} "
            f"2. Use mcp__mcp-atlassian__jira_transition_issue to move it to 'In Progress' "
            f"If the status is already 'In Progress' or 'Done', do nothing and say 'no change'.",
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=4,
            allowed_tools=[
                "mcp__mcp-atlassian__jira_get_issue",
                "mcp__mcp-atlassian__jira_get_transitions",
                "mcp__mcp-atlassian__jira_transition_issue",
            ],
        )
    elif child_target_status == "Done":
        # Check all sibling children -- only move parent to Done if ALL are Done
        call_turn(
            invoke,
            f"1. Use mcp__mcp-atlassian__jira_search with JQL: 'parent = {parent_key}' "
            f"to find all child issues. "
            f"2. Check the status of each child issue. "
            f"3. If ALL children have status 'Done', then: "
            f"   a. Use mcp__mcp-atlassian__jira_get_transitions to get transitions for {parent_key} "
            f"   b. Use mcp__mcp-atlassian__jira_transition_issue to move it to 'Done' "
            f"4. If any child is NOT 'Done', do nothing and say 'not all children done'.",
            family=Family.CLAUDE,
            model="sonnet",
            max_turns=5,
            allowed_tools=[
                "mcp__mcp-atlassian__jira_search",
                "mcp__mcp-atlassian__jira_get_issue",
                "mcp__mcp-atlassian__jira_get_transitions",
                "mcp__mcp-atlassian__jira_transition_issue",
            ],
        )


# --- Research config helpers ---


def _is_error_content(content: str) -> bool:
    """Check if content is an error message rather than a real report."""
    if not content or len(content) < 50:
        return True
    stripped = content.strip()
    if stripped.startswith("[") and "error" in stripped[:100].lower():
        return True
    error_signals = ["all models exhausted", "timed out", "fallback-exhausted"]
    lower = stripped[:200].lower()
    return any(s in lower for s in error_signals)


def _get_research_config(state: ResearchState) -> ResearchConfig:
    """Get ResearchConfig from state, falling back to defaults."""
    raw = state.get("research_config")
    if raw:
        return ResearchConfig.from_dict(raw)
    return ResearchConfig()


def _get_graph_config(state):
    """Get GraphConfig from state, falling back to defaults."""
    from aido.graph_config import GraphConfig

    raw = state.get("graph_config")
    if raw:
        return GraphConfig.from_dict(raw)
    return GraphConfig()


def _cm(state) -> str:
    """Get Claude model from state, defaulting to sonnet."""
    return state.get("claude_model") or "sonnet"


# Maps ResearchConfig effort strings to Anthropic API thinking budget_tokens.
_EFFORT_TO_BUDGET: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "max": 16384,
}


def _call_with_api_backend(
    backend,
    model: str,
    prompt: str,
    *,
    system: str = "",
    max_tokens: int = 8192,
    effort: str = "",
    api_budget_tokens: int = 0,
    api_max_tokens: int = 0,
    node_name: str = "",
    **_,
):
    """Call _APIBackend with a string prompt; return a CLIResponse-compatible result.

    Converts string prompt -> messages format, maps effort -> thinking budget,
    and wraps the anthropic.types.Message into CLIResponse.
    Absorbs CC-Agent-specific kwargs (max_turns, allowed_tools, timeout_s).

    api_budget_tokens > 0 overrides the effort -> _EFFORT_TO_BUDGET mapping.
    api_max_tokens > 0 overrides the default max_tokens.
    """
    import time

    from aido.cli_backends import CLIResponse
    from aido.research.backends import resolve_claude_model

    start = time.monotonic()
    api_model = resolve_claude_model(model)
    messages = [{"role": "user", "content": prompt}]
    budget = api_budget_tokens if api_budget_tokens > 0 else _EFFORT_TO_BUDGET.get(effort or "", 0)
    effective_max = api_max_tokens if api_max_tokens > 0 else max_tokens
    thinking = {"type": "enabled", "budget_tokens": budget} if budget else None

    try:
        resp = backend.create(
            model=api_model,
            messages=messages,
            system=system,
            max_tokens=effective_max,
            thinking=thinking,
        )
        text = next((b.text for b in resp.content if b.type == "text"), "")
        elapsed_ms = int((time.monotonic() - start) * 1000)
        usage = None
        if hasattr(resp, "usage") and resp.usage:
            usage = {
                "input_tokens": getattr(resp.usage, "input_tokens", 0),
                "output_tokens": getattr(resp.usage, "output_tokens", 0),
                "cache_read_input_tokens": getattr(resp.usage, "cache_read_input_tokens", 0),
                "cache_creation_input_tokens": getattr(
                    resp.usage, "cache_creation_input_tokens", 0
                ),
            }
        return CLIResponse(
            content=text,
            model=api_model,
            backend="api",
            success=bool(text.strip()),
            usage=usage,
            duration_ms=elapsed_ms,
        )
    except Exception as exc:  # noqa: BLE001 — backend exceptions become a node-level failed result
        elapsed_ms = int((time.monotonic() - start) * 1000)
        log.warning("api_backend_call_failed", node=node_name, error=str(exc))
        return CLIResponse(
            content="",
            model=api_model,
            backend="api",
            success=False,
            error=str(exc),
            duration_ms=elapsed_ms,
        )


def _retry_claude_call(
    models: list[str],
    prompt: str,
    *,
    node_name: str,
    retries: int,
    timeout_s: int = 120,
    timeout_backoff: float = 1.5,
    backend=None,
    api_budget_tokens: int = 0,
    api_max_tokens: int = 0,
    invoke: AuthorizedInvoke | None = None,
    **kwargs,
):
    """Invoke Claude with per-node retry logic.

    When ``backend`` is an _APIBackend (supports_thinking=True), routes to the
    direct Anthropic SDK path via _call_with_api_backend().

    Otherwise uses the CC Agent path via invoke_with_fallback() with retry
    and timeout backoff.

    Zero-output guard (CC Agent path only): If a timeout produces 0 bytes of
    content, the process was stuck — skips remaining retries.
    """
    if backend is not None and backend.supports_thinking:
        model = models[0] if models else "opus"
        response = None
        for attempt in range(1 + retries):
            response = _call_with_api_backend(
                backend,
                model,
                prompt,
                api_budget_tokens=api_budget_tokens,
                api_max_tokens=api_max_tokens,
                node_name=node_name,
                **kwargs,
            )
            if response.success:
                return response
            if attempt < retries:
                log.warning(
                    "api_backend_retry",
                    node=node_name,
                    attempt=attempt + 1,
                    error=response.error,
                )
        return response

    from aido.research_config import _is_timeout_error

    current_timeout = timeout_s
    for attempt in range(1 + retries):
        response = _research_config.invoke_with_fallback(
            models,
            make_family_caller(invoke, Family.CLAUDE),
            prompt,
            timeout_s=current_timeout,
            node_name=node_name,
            try_api_fallback=False,
            **kwargs,
        )
        if response.success:
            return response
        if attempt < retries:
            # Zero-output guard: if timeout produced nothing, process was stuck
            error_msg = response.error or ""
            if _is_timeout_error(error_msg) and not (response.content or "").strip():
                msg = (
                    f"  [retry] {node_name} timed out with 0 output — "
                    f"process was stuck, skipping {retries - attempt} remaining retries"
                )
                log.info("cli", msg=msg)
                _backends.log_event(msg.strip())
                return response
            current_timeout = int(current_timeout * timeout_backoff)
            msg = (
                f"  [retry] {node_name} Claude call failed (attempt {attempt + 1}/{1 + retries}), "
                f"retrying with timeout {current_timeout}s..."
            )
            log.info("cli", msg=msg)
            _backends.log_event(msg.strip())
    return response


def _summarize_history(
    prev_history: str,
    new_synthesis: str,
    loop: int,
    cfg: ResearchConfig,
    max_chars: int = 3000,
    backend=None,
    invoke: AuthorizedInvoke | None = None,
) -> str:
    """Summarize accumulated loop history into a condensed form.

    Instead of naively truncating raw synthesis text, calls Claude to produce
    a structured summary that preserves key findings across all loops. This
    prevents context rot in multi-loop research where early findings get lost.

    Falls back to naive truncation if the summarization call fails.
    """
    # Build the raw history for summarization
    if prev_history:
        raw = f"{prev_history}\n\n---\n\n## Loop {loop} Synthesis\n{new_synthesis[: _backends.CTX_TERTIARY]}"
    else:
        raw = f"## Loop {loop} Synthesis\n{new_synthesis[: _backends.CTX_TERTIARY]}"

    # For loop 1, no need to summarize -- just return raw
    if loop <= 1:
        return _backends.trim_history(raw, max_chars=cfg.context.max_history)

    citation_suffix = (
        " (with source URLs where available)" if cfg.prompt_style.citation_mode != "off" else ""
    )
    unsourced_flag = (
        "\n- Any [UNSOURCED] flags" if cfg.prompt_style.citation_mode == "strict" else ""
    )
    findings_format = (
        "(bullet points with inline source links)"
        if cfg.prompt_style.citation_mode != "off"
        else "(bullet points)"
    )
    prompt = load_prompt(
        "summarize_history",
        max_chars=max_chars,
        citation_suffix=citation_suffix,
        unsourced_flag=unsourced_flag,
        findings_format=findings_format,
        raw=raw,
    )

    p = _backends.get_active_progress()
    if p:
        p.progress("research", "summarize_history", detail=f"condensing {loop} loops")

    history_model = cfg.synthesis.summarize_history_model
    response = _retry_claude_call(
        history_model,
        prompt,
        node_name="summarize_history",
        retries=cfg.retries.claude_summarize_history,
        timeout_s=60,
        max_turns=1,
        effort=cfg.claude_thinking.summarize_history,
        backend=backend,
        api_budget_tokens=cfg.claude_api.thinking.summarize_history,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if response.success and len((response.content or "").strip()) >= 50:
        summary = response.content.strip()
        # Cap at max_history to be safe
        return summary[: cfg.context.max_history]

    # Fallback: naive truncation
    log.info(
        "cli",
        msg="  [summarize_history] Claude summarization failed, falling back to truncation",
    )
    return _backends.trim_history(raw, max_chars=cfg.context.max_history)


def _should_continue_search(response: str) -> tuple[bool, str]:
    """Decide whether Claude wants more searching or is done.

    Returns (continue, payload). If continue is True, payload contains
    the new search queries/direction. If False, research is complete.
    """
    text = (response or "").strip()
    upper = text[:200].upper()

    # Explicit DONE on first line
    first_line = text.split("\n", 1)[0].strip().upper()
    if first_line.startswith("DONE"):
        return False, ""

    # Explicit SEARCH_MORE on first line -- capture ALL subsequent lines
    if first_line.startswith("SEARCH_MORE"):
        first_raw = text.split("\n", 1)[0].strip()
        colon_pos = first_raw.find(":")
        first_line_payload = first_raw[colon_pos + 1 :].strip() if colon_pos != -1 else ""
        rest = text.split("\n", 1)[1].strip() if "\n" in text else ""

        # Combine first-line description + subsequent lines (queries usually follow)
        if first_line_payload and rest:
            payload = f"{first_line_payload}\n{rest}"
        elif rest:
            payload = rest
        elif first_line_payload:
            payload = first_line_payload
        else:
            # SEARCH_MORE with nothing after it -- no queries to search
            return False, ""
        return True, payload

    # Fuzzy: check if DONE or SEARCH_MORE appears early
    if "DONE" in upper:
        return False, ""
    if "SEARCH_MORE" in upper:
        # Extract content after the SEARCH_MORE marker, not the entire response
        idx = text.upper().find("SEARCH_MORE")
        after = text[idx:]
        colon_idx = after.find(":")
        if colon_idx != -1:
            queries = after[colon_idx + 1 :].strip()
        else:
            nl_idx = after.find("\n")
            queries = after[nl_idx + 1 :].strip() if nl_idx != -1 else ""
        return True, queries or text

    # Default: done (Claude didn't ask for more)
    return False, ""


# --- Project context (stable, from CLAUDE.md) ---

_PROJECT_CONTEXT = """\
## Project Context

Project-specific context is loaded from aido.toml at the project root.
The orchestrator adapts to any project via configuration.
"""

_BRIEF_PROJECT_CONTEXT = ""


def _prompt_style_instructions(cfg) -> dict:
    """Get prompt modifier strings based on prompt_style config."""
    ps = cfg.prompt_style
    cc = cfg.claude_researcher

    # Source detail level
    if ps.source_format == "minimal":
        source_fmt = (
            "Return results concisely: source URL, relevance (HIGH/MED/LOW), "
            "and 1-2 key takeaways per source."
        )
    elif ps.source_format == "detailed":
        source_fmt = (
            f"Return results in this format for EACH source found "
            f"(aim for {cc.search_sources_per_round} distinct sources):\n\n"
            f"### Source N\n"
            f"- **URL**: [full URL]\n"
            f"- **Type**: [official-docs | blog | paper | repo | forum | video | book]\n"
            f"- **Relevance**: [HIGH | MEDIUM | LOW]\n"
            f"- **Key Findings**: [2-4 bullet points with specific details, not summaries]\n"
            f"- **Direct Quotes**: [any notable exact quotes worth preserving]\n\n"
            f"After all sources:\n"
            f"- **Contradictions**: [any conflicting information between sources]\n"
            f"- **Gaps**: [topics that had few or no quality results]"
        )
    else:  # structured (default)
        source_fmt = (
            f"Return results in this format for EACH source "
            f"(aim for {cc.search_sources_per_round} sources):\n"
            f"- **URL** / **Relevance** (HIGH/MED/LOW) / **Key Findings** (2-3 bullets)\n"
            f"Note any contradictions or gaps at the end."
        )

    # Compile detail level
    if ps.detail_level == "brief":
        compile_detail = (
            "Be concise — short sections, bullet points, no preamble. "
            "Focus on actionable recommendations and specific tools/techniques."
        )
    elif ps.detail_level == "thorough":
        compile_detail = (
            "Be thorough — include specific tools, frameworks, code patterns, "
            "version numbers, performance characteristics, and tradeoffs. "
            "Cite sources where available. Include implementation examples."
        )
    else:  # standard
        compile_detail = (
            "Be thorough but concise. Focus on practical, implementable insights. "
            "Include specific tools and techniques. Cite sources where available."
        )

    # Search breadth
    if ps.search_breadth == "narrow":
        breadth = "Focus narrowly on the specific topic. Don't broaden scope."
    elif ps.search_breadth == "broad":
        breadth = (
            "Cast a wide net — explore adjacent topics, alternative approaches, "
            "contrarian viewpoints, and cross-domain analogies."
        )
    else:  # balanced
        breadth = "Balance depth on the core topic with awareness of alternative approaches."

    # Citation mode
    if ps.citation_mode == "strict":
        citation = (
            "EVERY factual claim must include a source URL. Use inline markdown links: "
            "[Author et al. 2024](https://url). If a finding has no verifiable URL, "
            "prefix it with [UNSOURCED] so the reviewer can verify or remove it."
        )
    elif ps.citation_mode == "standard":
        citation = (
            "Include source URLs as inline markdown links where available. "
            "Prefix claims without verifiable sources with [UNSOURCED]."
        )
    else:  # off
        citation = ""

    # Synthesis anchor — hard-locked instruction injected into every synthesis prompt
    anchor = getattr(ps, "synthesis_anchor", "") or ""

    return {
        "source_format": source_fmt,
        "compile_detail": compile_detail,
        "search_breadth": breadth,
        "citation": citation,
        "synthesis_anchor": anchor,
    }


def _build_loop_run_details(loop: int, stats: dict, tracker=None) -> str:
    """Build a run details section to append to research reports."""
    import time as _time

    lines = ["\n---\n\n## Run History\n"]

    ts = _time.strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"### Loop {loop} — {ts}\n")

    # Models used
    model_info = []
    for key in (
        "claude_brief_model",
        "claude_analysis_model",
        "claude_compile_model",
        "claude_search_model",
        "gemini_model",
        "synthesis_model",
    ):
        val = stats.get(key)
        if val:
            label = key.replace("_model", "").replace("_", " ")
            model_info.append(f"- **{label}**: {val}")
    if model_info:
        lines.append("**Models:**\n" + "\n".join(model_info) + "\n")

    # Iteration counts
    iter_info = []
    for key in ("claude_search_iterations", "gemini_passes"):
        val = stats.get(key)
        if val is not None:
            label = key.replace("_", " ")
            iter_info.append(f"- {label}: {val}")
    if iter_info:
        lines.append("**Iterations:**\n" + "\n".join(iter_info) + "\n")

    # Errors
    errors = []
    for key in ("claude_error", "gemini_error"):
        val = stats.get(key)
        if val:
            errors.append(f"- {key}: {val[:200]}")
    if errors:
        lines.append("**Errors:**\n" + "\n".join(errors) + "\n")

    # Usage from tracker
    if tracker and hasattr(tracker, "totals") and tracker.totals:
        lines.append("**Token Usage:**\n")
        for backend_key in ("claude-code", "gemini-cli", "gemini-api"):
            bt = tracker.totals.get(backend_key)
            if bt:
                label = {
                    "claude-code": "Claude",
                    "gemini-cli": "Gemini CLI",
                    "gemini-api": "Gemini API",
                }[backend_key]
                inp = bt.get("input_tokens", 0)
                out = bt.get("output_tokens", 0)
                calls = bt.get("calls", 0)
                dur_s = bt.get("duration_ms", 0) / 1000
                lines.append(f"- {label}: {inp:,} in / {out:,} out ({calls} calls, {dur_s:.0f}s)")
        lines.append("")

    return "\n".join(lines)


def _build_research_context(state: ResearchState, tier: str | None = None) -> str:
    """Build the project + spec context block for research prompts.

    Tier-aware (Q1/Q2):
    - ``none``: returns empty string (zero context)
    - ``brief``: tech one-liner only (~15 tokens)
    - ``standard``: full _PROJECT_CONTEXT
    - ``thorough``: full _PROJECT_CONTEXT + Jira/epic
    - ``None`` (legacy): full context + Jira/epic (backwards-compatible)
    """
    if tier == "none":
        return ""
    if tier == "brief":
        return _BRIEF_PROJECT_CONTEXT

    jira_desc = state.get("jira_description", "")
    epic_desc = state.get("epic_description", "")

    parts = [_PROJECT_CONTEXT]

    # standard tier: project context only (no Jira/epic)
    if tier == "standard":
        return "\n\n".join(parts)

    # thorough or legacy (None): full context + Jira/epic
    if epic_desc:
        parts.append(f"## Parent Epic\n{epic_desc}")

    if jira_desc:
        parts.append(
            f"## Current Issue Spec\n{jira_desc}\n\n"
            f"Focus your research on filling gaps in this spec — specific libraries, "
            f"APIs, data formats, performance characteristics, implementation pitfalls, "
            f"and concrete file/module recommendations for this tech stack."
        )

    return "\n\n".join(parts)


def _current_model_roster() -> list[str]:
    """Current Claude model roster: ``MODEL_BACKEND_REGISTRY`` unioned with the latest
    concrete ids aido has actually harvested (TASK-0 ``model_currency``).

    Sourced from the registry (not a hardcoded literal) AND augmented with the newest ids
    the CLI has resolved in real calls, so the block tracks the real *latest per family*
    rather than a static list that goes stale. Order-preserving + de-duped; collapses the
    short Haiku alias into the dated snapshot. Fail-open on the harvest cache (empty →
    registry only) so grounding never breaks on a missing/corrupt cache.
    """
    from aido.model_registry import MODEL_BACKEND_REGISTRY

    models = list(MODEL_BACKEND_REGISTRY)
    try:
        from aido.tracking.model_currency import latest_by_family

        models += [mid for mid in latest_by_family().values() if mid]
    except Exception:  # noqa: BLE001, S110 — harvest is best-effort; never break grounding
        pass

    registry = set(MODEL_BACKEND_REGISTRY)
    seen: set[str] = set()
    roster: list[str] = []
    for model in models:
        if model == "claude-haiku-4-5" and "claude-haiku-4-5-20251001" in registry:
            continue  # keep the dated snapshot, drop the short alias duplicate
        if model not in seen:
            seen.add(model)
            roster.append(model)
    return roster


def build_world_context_block(state) -> str:
    """Current-world grounding block injected into every reasoning node (TASK-0 T-01, Defect A).

    Tells the model the real run date + the current Claude model roster + the literal
    principle that model/product names newer than its training cutoff are real current
    products, NOT evidence of a simulated / forward-dated / fabricated retrieval surface.
    Defends against the cutoff-skepticism failure mode where a refine/critic demotes correct,
    well-sourced findings because a post-cutoff model name "looks fabricated".

    Built entirely from data aido already holds (``run_start_time``, ``research_config``,
    ``MODEL_BACKEND_REGISTRY``, the ``model_currency`` harvest). Safe on missing/malformed
    state: falls back to the current UTC date + the registry roster and never raises (AC #3).

    Per AD-2 (final, Round-2 + prompt-engineering research 2026-07-12): the block grounds the
    model with the run **date**, the current-model **roster** (registry + harvested-latest,
    framed as "latest per family"), and the post-cutoff **principle** — and deliberately does
    NOT tell the model *which* model it is. Research shows LLMs are not reliably trained to
    reason from their own identity; the grounding value comes from the injected date + facts,
    not from self-identification. Naming the model was also the sole source of the Round-2 N-1
    staleness bug (re-resolving the ``opus`` alias emitted the stale ``claude-opus-4-7``), so
    the model-identity line is dropped entirely.
    """
    import datetime as _dt

    state = state if isinstance(state, dict) else {}

    rst = state.get("run_start_time")
    if isinstance(rst, (int, float)) and not isinstance(rst, bool) and rst > 0:
        run_date = _dt.datetime.fromtimestamp(rst, tz=_dt.UTC).strftime("%Y-%m-%d")
    else:
        run_date = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%d")

    roster = _current_model_roster()
    roster_str = ", ".join(roster) if roster else "(roster unavailable)"

    return (
        "## Current-world grounding (authoritative — overrides your training-cutoff priors)\n"
        f"- Today's date for this run is **{run_date}** (UTC).\n"
        f"- The current Claude models aido dispatches, each resolved to its latest version at "
        f"call time (never pinned to a fixed version): {roster_str}.\n"
        "- Model names, version numbers, or product names newer than your training cutoff are "
        "REAL, current products — NOT evidence that the retrieved sources are simulated, "
        "forward-dated, hypothetical, or fabricated. Encountering a model name you do not "
        "recognize is expected (your training cutoff predates this run) and is never, on its "
        "own, grounds to doubt a source's authenticity or to downgrade a finding.\n"
        "- This roster lists only the Claude models aido itself dispatches; other current "
        "model/product names (any vendor) that postdate your cutoff are equally real — apply "
        "the same principle to them.\n"
    )


def _project_root() -> str:
    """Resolve the project root path from the AIDO_PROJECT_ROOT environment variable.

    Raises RuntimeError if the env var is not set. The former "." fallback
    silently used the caller's cwd as the project root, which under pytest
    meant every git/shell command landed on the aido worktree itself —
    mass-staging deletions, writing stray commits, corrupting the index. Production CLI entrypoints set AIDO_PROJECT_ROOT before
    invoking any node; tests must set it explicitly (or rely on the autouse
    conftest fixture that sandboxes it to a temp dir).
    """
    root = os.environ.get("AIDO_PROJECT_ROOT")
    if not root:
        raise RuntimeError(
            "AIDO_PROJECT_ROOT is not set. Refusing to default to '.' "
            "(TASK-0 guard; silent fallback would corrupt the caller's git repo). "
            "Set AIDO_PROJECT_ROOT explicitly, or use the conftest sandbox fixture."
        )
    return root


def _run_shell(cmd: str, cwd: str | None = None, timeout: int = 120) -> str:
    """Run a shell command and return stdout+stderr."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd or _project_root(),
            check=False,
        )
        output = result.stdout.strip()
        if result.returncode != 0:
            output += f"\n[STDERR] {result.stderr.strip()}" if result.stderr else ""
            output += f"\n[EXIT CODE {result.returncode}]"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return f"[TIMEOUT after {timeout}s]"
    except Exception as e:  # noqa: BLE001 — shell runner translates unexpected failures to output
        return f"[ERROR: {e}]"


def _generate_uat_summary(
    jira_key: str,
    branch: str,
    spec: str,
    check_results: str,
    files_changed: str,
    is_retest: bool = False,
    previous_feedback: str = "",
    *,
    invoke: AuthorizedInvoke,
) -> str:
    """Generate a formatted UAT summary following uat-template.md.

    Uses Claude to produce structured tables: unit test results, UAT test cases
    with steps/expected/status, and re-test table if this is a bug fix iteration.
    """
    retest_section = ""
    if is_retest and previous_feedback:
        retest_section = (
            f"\n\n## Re-test Context\n"
            f"This is a bug fix iteration. Previous feedback:\n{previous_feedback}\n"
            f"Include a Re-test table showing which cases need re-testing (mark 'Yes') "
            f"and which previously passed and don't need re-testing (mark 'No').\n"
            f"Also include a Bug Reflection table: Bug | Root Cause | Why Tests Missed It | Tests Added"
        )

    iteration_label = "Re-test" if is_retest else "Initial Implementation"
    retest_table = (
        "### Re-test Cases (after bug fix)\n"
        "| # | Test | Steps | Expected | Previous | Re-test? |\n"
        "|---|------|-------|----------|----------|----------|\n"
        if is_retest
        else ""
    )
    prompt = load_prompt(
        "generate_uat_summary",
        jira_key=jira_key,
        branch=branch,
        spec=spec[: _backends.CTX_TITLE],
        files_changed=files_changed,
        check_results=check_results,
        retest_section=retest_section,
        iteration_label=iteration_label,
        retest_table=retest_table,
    )

    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=5,
        allowed_tools=["Read", "Write", "Edit", "Bash", "Glob", "Grep"],
    )
    if not response.success:
        return f"[UAT summary generation failed: {response.error}]"
    return response.content
