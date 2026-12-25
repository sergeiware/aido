"""Research graph nodes — all research node functions in one module.

Includes:
  - Core research nodes: claude_researcher_node, gemini_researcher_node, merge_findings_node
  - Jira integration: read_jira_for_research_node, write_research_to_jira_node
  - Commit: commit_report_node
  - Prompt crafting: craft_claude_search_prompt_node, craft_gemini_search_prompt_node, merge_search_prompts_node
  - Gap analysis: gap_analysis_node, gap_analysis_gemini_node, merge_gap_analysis_node
  - Cross-review: cross_review_claude_node, cross_review_gemini_node
  - Helpers: _extract_urls, _split_sections, _validate_citations,
             _cap_report_for_synthesis, _check_convergence
"""

from __future__ import annotations

import json as _json
import math as _math
import os
import re
import subprocess
from typing import Literal

import structlog
from langgraph.graph import END
from langgraph.types import Command

import aido.cli_backends as _backends
import aido.research_config as _research_config
from aido.cli_backends import (
    CTX_HISTORY,
    CTX_SECONDARY,
    CTX_TERTIARY,
)
from aido.depth import MODE_DUAL, MODE_SOLO
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn, make_family_caller
from aido.nodes.common import (
    _build_loop_run_details,
    _build_research_context,
    _get_research_config,
    _is_error_content,
    _prompt_style_instructions,
    _retry_claude_call,
    _should_continue_search,
    _summarize_history,
)
from aido.prompts import load_prompt
from aido.research.backends import make_backend
from aido.research_config import ResearchConfig
from aido.state import ResearchState
from aido.tracking.cc_usage import push_cc_events_async
from aido.tracking.usage_db import record_research_run as _record_usage

log = structlog.get_logger("aido.research.nodes")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _extract_urls(text: str) -> list[str]:
    """Extract all URLs from text."""
    return _URL_RE.findall(text)


# ---------------------------------------------------------------------------
# E1: Scratchpad summarization helper
# ---------------------------------------------------------------------------


def _summarize_to_scratchpad(
    findings: str,
    config: ResearchConfig,
    worker_name: str = "worker",
    *,
    invoke: AuthorizedInvoke | None = None,
) -> dict:
    """Summarize raw research findings into a structured ScratchpadEntry dict.

    Uses a cheap model (configurable via scratchpad_model) to produce:
      {"key_findings": [...], "open_gaps": [...], "source_references": [...], "confidence": 0.0-1.0}

    Falls back to a minimal synthetic entry on failure so the pipeline never blocks.
    """
    if not findings or not findings.strip():
        return {"key_findings": [], "open_gaps": [], "source_references": [], "confidence": 0.0}

    prompt = load_prompt("scratchpad_summarize", findings=findings[:8000])

    response = _retry_claude_call(
        config.scratchpad_model,
        prompt,
        node_name=f"scratchpad/{worker_name}",
        retries=1,
        timeout_s=60,
        max_turns=1,
        effort="low",
        backend=make_backend(config.backend),
        invoke=invoke,
    )

    if response.success and response.content:
        raw = response.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1]
            raw = raw.removeprefix("json")
            raw = raw.strip()
        try:
            entry = _json.loads(raw)
            # Validate required fields
            entry.setdefault("key_findings", [])
            entry.setdefault("open_gaps", [])
            entry.setdefault("source_references", [])
            entry.setdefault("confidence", 0.5)
            entry["confidence"] = float(max(0.0, min(1.0, entry["confidence"])))
            return entry
        except Exception:  # noqa: BLE001, S110 - malformed optional model JSON falls back safely
            pass

    # Fallback: extract URLs as source references, synthetic structure
    urls = _extract_urls(findings)
    return {
        "key_findings": [findings[:200]] if findings else [],
        "open_gaps": [],
        "source_references": urls[:5],
        "confidence": 0.3,
    }


# ---------------------------------------------------------------------------
# E3: SPRT early stopping
# ---------------------------------------------------------------------------


def _check_sprt_stop(history: list[int], config) -> bool:
    """SPRT stopping condition: returns True when adversarial rounds have converged.

    Fires when the last `consecutive_rounds` entries are all <= `min_new_findings`.
    Requires at least `min_rounds` entries before it can fire.
    """
    if not history:
        return False
    min_rounds = getattr(config, "min_rounds", 1)
    min_new = getattr(config, "min_new_findings", 2)
    consecutive = getattr(config, "consecutive_rounds", 2)
    if len(history) < max(min_rounds, consecutive):
        return False
    recent = history[-consecutive:]
    return all(c <= min_new for c in recent)


# ---------------------------------------------------------------------------
# E5: MoA confidence-weighted aggregation
# ---------------------------------------------------------------------------


def _moa_weights(conf_a: float, conf_b: float, tau: float = 1.0) -> tuple[float, float]:
    """Temperature-scaled softmax weights for MoA path aggregation (E5).

    W_i = exp(C_i / tau) / sum(exp(C_j / tau))
    tau=1.0 default per design doc OQ7 resolution.
    """
    w_a = _math.exp(conf_a / tau)
    w_b = _math.exp(conf_b / tau)
    total = w_a + w_b
    if total == 0:
        return 0.5, 0.5
    return w_a / total, w_b / total


# ---------------------------------------------------------------------------
# E4: Retrieval tool router
# ---------------------------------------------------------------------------


def _direct_read(url: str, timeout_s: int = 30) -> str:
    """Fetch and read a URL, returning plain text content (E4 direct_read tool)."""
    import urllib.request

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "aido-research/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(131072)  # 128KB cap
            content_type = resp.headers.get("Content-Type", "")
            if "text" in content_type:
                return raw.decode("utf-8", errors="replace")
            return f"[binary content at {url} — not readable as text]"
    except Exception as e:  # noqa: BLE001 - direct URL reads are best-effort
        return f"[direct_read failed for {url}: {e}]"


def _route_retrieval_tool(tool_call: dict, cfg: ResearchConfig) -> str:
    """Dispatch a structured retrieval tool call to the appropriate backend (E4).

    tool_call: {"tool": "keyword|direct_read|semantic", "query": "...", "url": "..."}
    Returns the retrieved content as a string.
    """
    tool = tool_call.get("tool", "keyword")
    query = tool_call.get("query", "")
    url = tool_call.get("url", "")

    if tool == "direct_read" and url and cfg.retrieval_tools.direct_read:
        # TASK-0: use fetch_and_extract() when web_fetch config is present
        web_fetch_cfg = getattr(cfg, "web_fetch", None)
        if web_fetch_cfg is not None:
            from aido.research.web_fetch import fetch_and_extract

            return fetch_and_extract(
                url, web_fetch_cfg.__dict__ if hasattr(web_fetch_cfg, "__dict__") else {}
            )
        return _direct_read(url)
    if tool == "semantic" and cfg.retrieval_tools.semantic:
        # Semantic search deferred until embedding infra; fall back to keyword
        return f"[semantic search not yet available — falling back to keyword: {query}]"
    # keyword (default): return the query for the researcher to issue via Gemini
    return query


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown text into (heading, body) sections by ## headers.

    Returns list of (heading_line, body_text) tuples. Content before the
    first ## header gets heading="".
    """
    sections: list[tuple[str, str]] = []
    current_heading = ""
    current_body: list[str] = []

    for line in text.split("\n"):
        if line.startswith("## "):
            if current_heading or current_body:
                sections.append((current_heading, "\n".join(current_body)))
            current_heading = line
            current_body = []
        else:
            current_body.append(line)

    if current_heading or current_body:
        sections.append((current_heading, "\n".join(current_body)))

    return sections


def _validate_citations(original_sections: list[tuple[str, str]], summary: str) -> str:
    """Find URLs in original sections that are missing from the summary.

    Returns an 'Additional Sources' block for any missing URLs, each with
    a one-line claim context from the original section.
    """
    original_urls: dict[str, str] = {}  # url -> context (section heading)
    for heading, body in original_sections:
        section_label = heading.strip("# ").strip() if heading else "Introduction"
        for url in _extract_urls(body):
            if url not in original_urls:
                original_urls[url] = section_label

    summary_urls = set(_extract_urls(summary))
    missing = {url: ctx for url, ctx in original_urls.items() if url not in summary_urls}

    if not missing:
        return ""

    lines = ["\n### Additional Sources (preserved from summarized sections)\n"]
    for url, context in missing.items():
        lines.append(f"- [{context}]({url})")

    return "\n".join(lines)


def _cap_report_for_synthesis(
    report_content: str,
    cap: int,
    cfg: ResearchConfig,
    *,
    invoke: AuthorizedInvoke | None = None,
) -> str:
    """Cap report_content for synthesis prompt, preserving citations.

    When report exceeds cap:
    1. Split into sections by ## headers
    2. Keep the most recent ~60% of sections intact
    3. Summarize older sections via haiku with citation-preserving instructions
    4. Post-validation: append any URLs lost during summarization
    5. Return capped content <= cap chars

    Returns report_content unchanged if under cap or cap is 0 (disabled).
    """
    if cap <= 0 or len(report_content) <= cap:
        return report_content

    sections = _split_sections(report_content)
    if len(sections) <= 1:
        # Single section — can't split meaningfully, return as-is
        return report_content

    # Keep the most recent ~60% of sections intact
    split_idx = max(1, len(sections) * 2 // 5)  # older 40%
    old_sections = sections[:split_idx]
    recent_sections = sections[split_idx:]

    # Build text for the old sections to summarize
    old_text = "\n".join(f"{h}\n{b}" if h else b for h, b in old_sections)

    # Summarize old sections with citation-preserving instructions
    summarize_model = cfg.synthesis.summarize_model
    prompt = load_prompt("cap_report_summarize", target_chars=cap // 10, old_text=old_text)

    p = _backends.get_active_progress()
    if p:
        p.progress("synthesis", "cap_report", detail=f"summarizing {len(old_text)} chars")

    response = _retry_claude_call(
        summarize_model,
        prompt,
        node_name="cap_report_summary",
        retries=1,
        timeout_s=60,
        max_turns=1,
        effort=cfg.claude_thinking.summarize_history,
        backend=make_backend(cfg.backend),
        api_budget_tokens=cfg.claude_api.thinking.summarize_history,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if response.success and len((response.content or "").strip()) >= 50:
        summary = response.content.strip()
        log.info(
            "report_capped",
            msg=(
                f"  [synthesis] Report capped: {len(report_content)} → summarized "
                f"{len(old_text)} chars of older sections ({response.model})"
            ),
            report_len=len(report_content),
            summarized_len=len(old_text),
            model=response.model,
        )
    else:
        # Fallback: simple truncation of old sections (preserving URLs in a block)
        summary = old_text[: cap // 4]
        log.warning(
            "cap_summarization_fallback",
            msg="  [synthesis] Cap summarization failed, using truncation fallback",
        )

    # Post-validation: catch any URLs haiku dropped
    additional_sources = _validate_citations(old_sections, summary)

    # Reassemble: summary + additional sources + recent sections
    recent_text = "\n".join(f"{h}\n{b}" if h else b for h, b in recent_sections)
    capped = f"## Prior Research Summary\n\n{summary}{additional_sources}\n\n{recent_text}"

    # Final safety: if still over cap, trim the summary portion
    if len(capped) > cap:
        overage = len(capped) - cap
        summary = summary[: max(100, len(summary) - overage)]
        capped = f"## Prior Research Summary\n\n{summary}{additional_sources}\n\n{recent_text}"

    _backends.log_event(
        f"[cap_report] {len(report_content)} → {len(capped)} chars "
        f"(cap={cap}, sections: {len(old_sections)} summarized, {len(recent_sections)} kept)"
    )
    return capped


def _check_convergence(prev_len: int, new_len: int, threshold: float = 0.05) -> bool:
    """Check if report growth rate is below convergence threshold.

    Returns True if the report grew by less than threshold (default 5%).
    """
    if prev_len <= 0:
        return False
    growth_rate = (new_len - prev_len) / prev_len
    return growth_rate < threshold


# ---------------------------------------------------------------------------
# Jira integration
# ---------------------------------------------------------------------------


def read_jira_for_research_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Read current Jira spec and parent epic to guide research focus."""
    p = _backends.get_active_progress()
    if p:
        p.progress("research", "jira_read", detail="reading Jira context")

    jira_key = state.get("jira_key", "")
    if not jira_key:
        return {"jira_description": "", "epic_description": ""}

    # Read the issue description and parent epic in one Claude call
    read_resp = call_turn(
        invoke,
        f"Use mcp__mcp-atlassian__jira_get_issue to read issue {jira_key} "
        f"with fields='description,parent'. "
        f"First, return the issue's description text. "
        f"Then, if the issue has a parent (epic), use mcp__mcp-atlassian__jira_get_issue "
        f"to read the parent issue too. "
        f"Format your response as:\n"
        f"DESCRIPTION:\n<issue description>\n\n"
        f"EPIC:\n<parent epic description or 'none'>",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=4,
        allowed_tools=["mcp__mcp-atlassian__jira_get_issue"],
    )
    if not read_resp.success:
        log.warning(
            "jira_read_failed",
            msg=f"[Warning] Failed to read {jira_key}: {read_resp.error}",
            jira_key=jira_key,
            error=read_resp.error,
        )
        return {"jira_description": "", "epic_description": ""}

    content = read_resp.content.strip()

    # Parse the structured response
    jira_description = ""
    epic_description = ""
    if "DESCRIPTION:" in content and "EPIC:" in content:
        parts = content.split("EPIC:", 1)
        jira_description = parts[0].replace("DESCRIPTION:", "", 1).strip()
        epic_raw = parts[1].strip()
        if epic_raw.lower() != "none":
            epic_description = epic_raw
    else:
        # Fallback: treat entire response as description
        jira_description = content

    return {"jira_description": jira_description, "epic_description": epic_description}


def write_research_to_jira_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Append research findings to a Jira issue description."""
    p = _backends.get_active_progress()
    if p:
        p.progress("research", "jira_update", detail="writing findings to Jira")
    jira_key = state.get("jira_key", "")
    synthesis = state.get("merged_report", "")

    if not jira_key or not synthesis:
        return {"jira_success": False}

    # Step 1: Read current description
    read_resp = call_turn(
        invoke,
        f"Use mcp__mcp-atlassian__jira_get_issue to read issue {jira_key} "
        f"with fields='description'. Return ONLY the raw description text, nothing else.",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=2,
        allowed_tools=["mcp__mcp-atlassian__jira_get_issue"],
    )
    if not read_resp.success:
        log.warning(
            "jira_read_failed",
            msg=f"[Warning] Failed to read {jira_key}: {read_resp.error}",
            jira_key=jira_key,
            error=read_resp.error,
        )
        return {"jira_success": False}

    current_description = read_resp.content.strip()

    # Step 2: Synthesize research into the existing description
    merge_resp = call_turn(
        invoke,
        f"Merge the following research findings into the existing Jira issue description. "
        f"The description follows this standard template structure — preserve ALL sections:\n\n"
        f"  h2. Context\n"
        f"  h2. Requirements\n"
        f"  h2. Acceptance Criteria (Given/When/Then format)\n"
        f"  h2. Constraints\n"
        f"  h2. Out of Scope\n"
        f"  h2. Files to Create/Modify\n"
        f"  h2. References\n\n"
        f"Rules:\n"
        f"- Enrich existing sections with specific technical details from the research\n"
        f"- Add concrete implementation guidance to Requirements and Constraints\n"
        f"- Update Files to Create/Modify if research reveals new files needed\n"
        f"- Add research references to the References section\n"
        f"- Do NOT remove or weaken existing acceptance criteria\n"
        f"- Do NOT add new sections outside the template\n"
        f"- Keep it concise — no verbose explanations, just actionable details\n"
        f"- Use Jira wiki markup (h2., h3., *, etc.)\n\n"
        f"Return ONLY the final merged description text, nothing else.\n\n"
        f"## Existing Description\n{current_description}\n\n"
        f"## Research Findings to Integrate\n{synthesis}",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=1,
    )
    if not merge_resp.success:
        log.warning(
            "jira_synthesize_failed",
            msg=f"[Warning] Failed to synthesize findings: {merge_resp.error}",
            error=merge_resp.error,
        )
        return {"jira_success": False}

    merged_description = merge_resp.content.strip()

    # Step 3: Update the description with the merged result
    update_resp = call_turn(
        invoke,
        f"Use mcp__mcp-atlassian__jira_update_issue to update issue {jira_key}. "
        f"Set the description field to EXACTLY the following text (do not modify it):\n\n"
        f"{merged_description}",
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=2,
        allowed_tools=["mcp__mcp-atlassian__jira_update_issue"],
    )

    if not update_resp.success:
        log.warning(
            "jira_update_failed",
            msg=f"[Warning] Failed to update {jira_key} description: {update_resp.error}",
            jira_key=jira_key,
            error=update_resp.error,
        )
        return {"jira_success": False}

    return {"jira_success": True}


# ---------------------------------------------------------------------------
# Refine analysis (--refine mode entry point)
# ---------------------------------------------------------------------------


def refine_analysis_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Analyze existing report for gaps and produce a refinement-focused query.

    Entry point for --refine mode. Runs before craft_prompt when refine_mode
    is true. Either uses the user's steering prompt (query) or auto-analyzes
    the report to identify weak areas.

    Key difference from gap_analysis_node: this runs at the START on a report
    from a PREVIOUS run, with optional human steering. Gap analysis runs
    BETWEEN loops on a report the current run produced.
    """
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    report = state.get("report_content", "")
    query = state.get("research_prompt", "")

    if not report:
        return {}

    claims = state.get("claims_to_resolve") or []
    p = _backends.get_active_progress()
    if p:
        mode = "citation claims" if claims else ("steered" if query else "auto")
        p.progress("refine", "analyzing", detail=f"analyzing existing report for gaps ({mode})")

    # TASK-0 T-01 (Defect A): current-world grounding slot for all refine prompts.
    from aido.nodes.common import build_world_context_block

    world_context = build_world_context_block(state)

    if claims:
        claims_text = "\n".join(
            f"- [{c.get('verdict', c.get('status', 'WARN'))}] "
            f"{c.get('ref', c.get('id', '?'))}: "
            f"{c.get('claim', '')} — {'; '.join(c['notes']) if isinstance(c.get('notes'), list) else c.get('note', c.get('notes', ''))}"
            for c in claims
        )
        prompt = load_prompt(
            "refine_analysis_claims",
            claims=claims_text,
            report=report[: cfg.synthesis.gap_analysis_input_cap],
            world_context=world_context,
        )
    elif query:
        prompt = load_prompt(
            "refine_analysis_steered",
            query=query,
            report=report[: cfg.synthesis.gap_analysis_input_cap],
            world_context=world_context,
        )
    else:
        prompt = load_prompt(
            "refine_analysis_auto",
            report=report[: cfg.synthesis.gap_analysis_input_cap],
            world_context=world_context,
        )

    response = _retry_claude_call(
        cfg.synthesis.model,
        prompt,
        node_name="refine_analysis",
        retries=cfg.retries.claude_gap_analysis,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=3,
        effort=cfg.claude_thinking.gap_analysis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.gap_analysis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        log.error(
            "refine_analysis_failed",
            msg=f"  [refine_analysis] Failed: {response.error}",
            error=response.error,
        )
        return {}

    content = response.content.strip()
    log.info(
        "refine_analysis_complete",
        msg=f"  [refine_analysis] Analysis: {len(content)} chars ({response.model})",
        content_len=len(content),
        model=response.model,
    )
    _backends.log_node_io("refine_analysis", prompt, content, model=response.model)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "refine_analysis",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )
    return {"merged_search_prompt": content, "token_usage_log": token_log}


# ---------------------------------------------------------------------------
# Prompt crafting
# ---------------------------------------------------------------------------


def craft_claude_search_prompt_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Refine raw query into a structured research prompt via Claude.

    In "dual" mode, writes to claude_findings (for later synthesis with Gemini's prompt).
    In "brief" mode, writes directly to merged_search_prompt.
    Skipped if craft_prompt is 'none'.
    """
    log.debug(
        "node_entry",
        graph="research",
        node="craft_search_prompt",
        loop=state.get("current_loop", 1),
    )
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)

    if cfg.prompt_style.craft_prompt == "none":
        return {}
    if state.get("prompt_pre_approved") and state.get("current_loop", 1) == 1:
        return {}
    # TASK-0 T-04 (D3=a): on a refine run, refine_analysis_node has already produced
    # the gap-targeted query in merged_search_prompt. Re-crafting from the original
    # research_prompt here would clobber it (the bug). Skip on the refine pass so the
    # gap-targeting that is the whole point of --refine reaches the researcher intact.
    if state.get("refine_mode") and state.get("current_loop", 1) == 1:
        return {}

    query = state.get("research_prompt", "")
    if not query:
        return {}

    is_dual = cfg.prompt_style.craft_prompt == "dual"

    p = _backends.get_active_progress()
    if p:
        mode_label = "claude strategist" if is_dual else "brief"
        p.progress("craft_prompt", mode_label, detail="refining query")

    prompt = load_prompt("craft_search_prompt", query=query)

    craft_model = cfg.prompt_style.craft_prompt_model
    response = _retry_claude_call(
        craft_model,
        prompt,
        node_name="craft_prompt_brief",
        retries=cfg.retries.craft_prompt,
        timeout_s=60,
        max_turns=1,
        effort=cfg.claude_thinking.craft_prompt,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.craft_prompt,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        log.warning(
            "craft_prompt_failed",
            msg=f"  [craft_prompt] Failed: {response.error}, using raw query",
            error=response.error,
        )
        if is_dual:
            return {"claude_findings": query}
        return {}

    crafted = response.content.strip()
    log.info(
        "craft_prompt_refined",
        msg=f"  [craft_prompt] Refined query: {len(crafted)} chars ({response.model})",
        crafted_len=len(crafted),
        model=response.model,
    )
    _backends.log_node_io("craft_prompt_brief", prompt, crafted, model=response.model)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "craft_claude_search_prompt",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )

    if is_dual:
        return {"claude_findings": crafted, "token_usage_log": token_log}
    return {"merged_search_prompt": crafted, "token_usage_log": token_log}


def craft_gemini_search_prompt_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Gemini independently generates a refined research prompt.

    Only activated when craft_prompt: "dual". Runs after the Claude craft
    node — both produce independent prompts that get merged by
    merge_search_prompts_node.
    """
    cfg = _get_research_config(state)
    if state.get("prompt_pre_approved") and state.get("current_loop", 1) == 1:
        return {}

    query = state["research_prompt"]
    report = state.get("report_content", "")
    context = _build_research_context(state)

    p = _backends.get_active_progress()
    if p:
        p.progress("craft_prompt", "gemini", detail="Gemini crafting prompt")

    if report:
        prompt = load_prompt(
            "craft_gemini_search_prompt_with_report",
            context=context,
            query=query,
            report=report[:CTX_SECONDARY],
        )
    else:
        prompt = load_prompt("craft_gemini_search_prompt", query=query)

    response = _research_config.invoke_with_fallback(
        cfg.gemini_researcher.model,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.timeouts.gemini_call_s,
        node_name="craft_prompt/gemini",
        cli_retries=cfg.retries.cli_timeout_retries,
    )

    if not response.success:
        _backends.log_event("[craft_prompt/gemini] Failed, using raw query as fallback")
        return {"gemini_findings": query}

    crafted = response.content.strip()
    log.info(
        "craft_prompt_gemini",
        msg=f"  [craft_prompt/gemini] Gemini prompt: {len(crafted)} chars ({response.model})",
        crafted_len=len(crafted),
        model=response.model,
    )
    _backends.log_node_io("craft_prompt_gemini", prompt, crafted, model=response.model)
    return {"gemini_findings": crafted}


def merge_search_prompts_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Merge Claude and Gemini's independently crafted prompts into one.

    Clears the temporary claude_findings/gemini_findings fields after merge.
    """
    claude_prompt = state.get("claude_findings", "")
    gemini_prompt = state.get("gemini_findings", "")
    original_query = state["research_prompt"]
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)

    p = _backends.get_active_progress()
    if p:
        p.progress("craft_prompt", "synthesize", detail="merging dual prompts")

    prompt = load_prompt(
        "merge_search_prompts",
        original_query=original_query,
        claude_prompt=claude_prompt,
        gemini_prompt=gemini_prompt,
    )

    response = _retry_claude_call(
        cfg.claude_researcher.search_prompt_model,
        prompt,
        node_name="synthesize_prompts",
        retries=cfg.retries.claude_synthesize_prompts,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=1,
        effort=cfg.claude_thinking.craft_prompt,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.craft_prompt,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        crafted = claude_prompt or original_query
    else:
        crafted = response.content.strip()

    log.info(
        "craft_prompt_synthesize",
        msg=f"  [craft_prompt/synthesize] Merged prompt: {len(crafted)} chars",
        crafted_len=len(crafted),
    )
    _backends.log_node_io(
        "synthesize_prompts", prompt, crafted, model=getattr(response, "model", "")
    )

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "merge_search_prompts",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )

    return {
        "claude_search_prompt": crafted,
        "merged_search_prompt": crafted,
        "claude_findings": "",
        "gemini_findings": "",
        "token_usage_log": token_log,
    }


# ---------------------------------------------------------------------------
# Core research nodes
# ---------------------------------------------------------------------------


def claude_researcher_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Deep research via Claude (reasoning) + Gemini (web search).

    V2 variant: lower max_turns for analysis (2) and compile (4) to reduce
    cost and latency vs stable's higher values (5/10). Graduated from research-x.

    D7: skipped when claude_researcher_enabled=False (Gemini-only mode).
    E1: writes structured scratchpad entry after research completes.
    """
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)

    # D7: Gemini-first mode — Claude researcher disabled
    if not cfg.claude_researcher_enabled:
        return {
            "claude_findings": "",
            "run_stats": {"claude_skipped": True, "claude_skip_reason": "disabled_d7"},
        }
    cc = cfg.claude_researcher
    ctx = cfg.context
    style = _prompt_style_instructions(cfg)
    query = state.get("merged_search_prompt") or state["research_prompt"]
    context = _build_research_context(state)
    loop = state.get("current_loop", 1)
    stats = dict(state.get("run_stats") or {})

    # Build baseline context
    report_context = ""
    report = state.get("report_content", "")
    if report:
        report_context = (
            f"\n\n## Existing Research Report (baseline — build on this, don't repeat it)\n"
            f"{report[: ctx.secondary]}\n"
        )

    loop_context = ""
    if loop > 1 and state.get("loop_history"):
        loop_context = (
            f"\n\n## Previous Research (Loop {loop - 1})\n"
            f"Build on this — do NOT repeat what's already covered.\n\n"
            f"{state['loop_history'][: ctx.history]}\n"
        )

    # --- Phase 1: Claude generates search brief ---
    p = _backends.get_active_progress()
    if p:
        p.progress("claude_research", "brief", detail="generating search queries")

    plan_prompt = load_prompt(
        "research_plan",
        initial_queries=cc.initial_queries,
        context=context,
        report_context=report_context,
        loop_context=loop_context,
        query=query,
    )
    tc = cfg.timeouts
    token_log: list[dict] = []
    plan_response = _retry_claude_call(
        cc.search_prompt_model,
        plan_prompt,
        node_name="claude_research/plan",
        retries=cfg.retries.claude_search_prompt,
        timeout_s=tc.claude_call_s,
        max_turns=1,
        effort=cfg.claude_thinking.search_prompt,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.search_prompt,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )
    if plan_response.usage:
        token_log.append(
            {
                "node": "claude_research/plan",
                "model": plan_response.model,
                "input_tokens": plan_response.usage.get("input_tokens", 0),
                "output_tokens": plan_response.usage.get("output_tokens", 0),
            }
        )
    if not plan_response.success:
        return {
            "claude_findings": f"[Claude plan error: {plan_response.error}]",
            "run_stats": {**stats, "claude_error": plan_response.error},
            "token_usage_log": token_log,
        }

    search_plan = plan_response.content
    stats["claude_brief_model"] = plan_response.model
    log.info(
        "claude_search_brief",
        msg=f"  [claude_research] Search brief: {len(search_plan)} chars ({plan_response.model})",
        plan_len=len(search_plan),
        model=plan_response.model,
    )

    # --- Phase 2: Iterative search loop ---
    accumulated_findings = ""
    search_iterations = 0

    for i in range(cc.max_search_iterations):
        search_iterations = i + 1
        if p:
            p.progress(
                "claude_research",
                "search",
                iteration=search_iterations,
                max_iterations=cc.max_search_iterations,
                detail=f"round {search_iterations}",
            )

        # Gemini searches the web
        search_prompt = load_prompt(
            "research_search",
            source_format=style["source_format"],
            search_breadth=style["search_breadth"],
            search_plan=search_plan,
        )
        search_response = _research_config.invoke_with_fallback(
            cc.search_model,
            make_family_caller(invoke, Family.GEMINI),
            search_prompt,
            timeout_s=tc.gemini_call_s,
            node_name="claude_research/search",
            cli_retries=cfg.retries.cli_timeout_retries,
        )

        if not search_response.success:
            log.warning(
                "claude_research_search_failed",
                msg=f"  [claude_research] Gemini search {i + 1} failed: {search_response.error}",
                round=i + 1,
                error=search_response.error,
            )
            break

        new_findings = search_response.content
        accumulated_findings += f"\n\n## Search Round {i + 1}\n{new_findings}"
        stats["claude_search_model"] = search_response.model
        log.info(
            "claude_research_search",
            msg=(
                f"  [claude_research] Search {i + 1}: {len(new_findings)} chars "
                f"from {search_response.model}"
            ),
            round=i + 1,
            findings_len=len(new_findings),
            model=search_response.model,
        )

        # Claude analyzes findings and decides: more searching or done?
        analysis_prompt = load_prompt(
            "research_analysis",
            query=query,
            accumulated_findings=accumulated_findings[: ctx.primary * 3],
        )
        analysis_response = _retry_claude_call(
            cc.analysis_model,
            analysis_prompt,
            node_name="claude_research/analysis",
            retries=cfg.retries.claude_analysis,
            timeout_s=tc.claude_call_s,
            max_turns=2,
            effort=cfg.claude_thinking.researcher,
            backend=_backend,
            api_budget_tokens=cfg.claude_api.thinking.researcher,
            api_max_tokens=cfg.claude_api.max_tokens,
            invoke=invoke,
        )

        if analysis_response.usage:
            token_log.append(
                {
                    "node": "claude_research/analysis",
                    "model": analysis_response.model,
                    "input_tokens": analysis_response.usage.get("input_tokens", 0),
                    "output_tokens": analysis_response.usage.get("output_tokens", 0),
                }
            )
        if not analysis_response.success:
            log.warning(
                "claude_research_analysis_failed",
                msg=f"  [claude_research] Analysis failed: {analysis_response.error}",
                error=analysis_response.error,
            )
            break

        stats["claude_analysis_model"] = analysis_response.model
        keep_going, new_queries = _should_continue_search(analysis_response.content)

        if not keep_going:
            log.info(
                "claude_research_complete",
                msg=f"  [claude_research] Research complete after {i + 1} search round(s)",
                rounds=i + 1,
            )
            break

        if not new_queries:
            log.info(
                "claude_research_no_queries",
                msg=f"  [claude_research] No queries extracted, stopping after {i + 1} round(s)",
                rounds=i + 1,
            )
            break
        search_plan = new_queries
        log.info(
            "claude_research_more_searches",
            msg=f"  [claude_research] More searches (round {i + 2})",
            next_round=i + 2,
        )

    stats["claude_search_iterations"] = search_iterations

    # --- Phase 3: Claude compiles final report ---
    if p:
        p.progress("claude_research", "compile", detail=f"after {search_iterations} search rounds")
    citation_line = f"- {style['citation']}\n\n" if style["citation"] else "\n"
    synthesis_anchor = f"{style['synthesis_anchor']}\n\n" if style.get("synthesis_anchor") else ""
    compile_prompt = load_prompt(
        "research_compile",
        context=context,
        report_context=report_context,
        loop_context=loop_context,
        query=query,
        accumulated_findings=accumulated_findings[: ctx.primary * 3],
        citation_line=citation_line,
        compile_detail=style["compile_detail"],
        synthesis_anchor=synthesis_anchor,
    )
    compile_timeout = tc.compile_call_s or tc.claude_call_s
    compile_response = _retry_claude_call(
        cc.compile_model,
        compile_prompt,
        node_name="claude_research/compile",
        retries=cfg.retries.claude_compile,
        timeout_s=compile_timeout,
        max_turns=4,
        effort=cfg.claude_thinking.researcher,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.researcher,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )
    stats["claude_compile_model"] = compile_response.model
    if compile_response.usage:
        token_log.append(
            {
                "node": "claude_research/compile",
                "model": compile_response.model,
                "input_tokens": compile_response.usage.get("input_tokens", 0),
                "output_tokens": compile_response.usage.get("output_tokens", 0),
            }
        )

    if not compile_response.success:
        content = accumulated_findings or f"[Claude compile error: {compile_response.error}]"
        _backends.log_node_io(
            "claude_research",
            compile_prompt,
            content,
            model=compile_response.model,
            loop=loop,
            extra={"status": "compile_failed", "findings_chars": len(accumulated_findings)},
        )
        return {"claude_findings": content, "run_stats": stats, "token_usage_log": token_log}

    _backends.log_node_io(
        "claude_research",
        compile_prompt,
        compile_response.content,
        model=compile_response.model,
        loop=loop,
        extra={"findings_chars": len(accumulated_findings), "search_iters": search_iterations},
    )

    # E1: Summarize into scratchpad if enabled (best-effort — never blocks pipeline)
    result: dict = {
        "claude_findings": compile_response.content,
        "run_stats": stats,
        "token_usage_log": token_log,
    }
    _overrides_c = state.get("config_overrides") or {}
    if cfg.extensions.scratchpad and _overrides_c.get("extensions_enabled") is not False:
        try:
            entry = _summarize_to_scratchpad(
                compile_response.content, cfg, worker_name="claude", invoke=invoke
            )
            result["scratchpad"] = {"claude": entry}
            log.info(
                "claude_research_scratchpad",
                msg=(
                    f"  [claude_research] Scratchpad: confidence={entry['confidence']:.2f}, "
                    f"{len(entry['key_findings'])} findings"
                ),
                confidence=entry["confidence"],
                key_findings=len(entry["key_findings"]),
            )
        except Exception as e:  # noqa: BLE001 - scratchpad must not block research
            log.warning(
                "claude_research_scratchpad_failed",
                msg=f"  [claude_research] Scratchpad failed (non-fatal): {e}",
                error=str(e),
            )

    return result


def gemini_researcher_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Independent broad research via Gemini CLI with two-layer iteration.

    Layer 1 (internal): Within each Gemini turn, Gemini is prompted to
    search broadly, identify gaps, and search again before responding.

    Layer 2 (external): Multiple Gemini turns where each pass builds on
    the previous one's findings, forcing critical self-review.

    Skipped entirely in solo mode (only Claude researcher runs).
    """
    cfg = _get_research_config(state)

    # Safety net: if solo mode, return empty immediately
    if cfg.mode == MODE_SOLO:
        return {"gemini_findings": "", "run_stats": {"gemini_skipped": True}}

    # Quota gate — skip Gemini if exhausted per platform integration
    try:
        from aido.quota_platform import get_quota_tiers as _get_quota_tiers
    except ImportError:

        def _get_quota_tiers(force_refresh: bool = False) -> tuple[str, str]:
            return ("NORMAL", "NORMAL")

    _, gemini_tier = _get_quota_tiers()
    if gemini_tier == "EXHAUSTED":
        log.warning(
            "gemini_research_skipped_quota",
            msg="  [gemini_research] EXHAUSTED — skipping (quota gate)",
            quota_tier=gemini_tier,
        )
        return {
            "gemini_findings": "",
            "run_stats": {"gemini_skipped": True, "gemini_skip_reason": "quota_exhausted"},
        }
    if gemini_tier == "RESTRICTED":
        log.warning(
            "gemini_research_restricted",
            msg="  [gemini_research] RESTRICTED — Flash fallback active",
            quota_tier=gemini_tier,
        )

    gc = cfg.gemini_researcher
    ctx = cfg.context
    style = _prompt_style_instructions(cfg)
    query = state.get("merged_search_prompt") or state["research_prompt"]
    context = _build_research_context(state)
    loop = state.get("current_loop", 1)
    stats = dict(state.get("run_stats") or {})

    # Include existing report as baseline context if provided
    report_context = ""
    report = state.get("report_content", "")
    if report:
        report_context = (
            f"\n\n## Existing Research Report (baseline — build on this, don't repeat it)\n"
            f"{report[: ctx.secondary]}\n"
        )

    loop_context = ""
    if loop > 1 and state.get("loop_history"):
        loop_context = (
            f"\n\n## Previous Research (Loop {loop - 1})\n"
            f"The following was found in the previous iteration. "
            f"Build on this — find NEW information not already covered. "
            f"Focus specifically on the gaps identified below.\n\n"
            f"{state['loop_history'][: ctx.history]}\n"
        )

    tc = cfg.timeouts
    accumulated = ""
    gemini_passes = 0
    prompt = query  # Default for log_node_io if loop doesn't run
    p = _backends.get_active_progress()

    for i in range(gc.max_external_iterations):
        gemini_passes = i + 1
        if p:
            phase = "broad_search" if i == 0 else "gap_fill"
            p.progress(
                "gemini_research",
                phase,
                iteration=gemini_passes,
                max_iterations=gc.max_external_iterations,
                detail=f"pass {gemini_passes}",
            )

        synthesis_anchor_g = (
            f"\n\n{style['synthesis_anchor']}" if style.get("synthesis_anchor") else ""
        )
        if i == 0:
            # First pass: broad research with internal iteration methodology
            citation_suffix_g = (
                f" — {style['citation']}" if style["citation"] else " with sources cited"
            )
            prompt = load_prompt(
                "gemini_research_first_pass",
                context=context,
                report_context=report_context,
                loop_context=loop_context,
                query=query,
                search_breadth=style["search_breadth"],
                internal_search_queries=gc.internal_search_queries,
                internal_gap_queries=gc.internal_gap_queries,
                citation_suffix=citation_suffix_g,
                target_sources=gc.target_sources,
                compile_detail=style["compile_detail"],
                synthesis_anchor=synthesis_anchor_g,
            )
        else:
            # Subsequent passes: gap-fill based on own findings
            prompt = load_prompt(
                "gemini_research_gap_fill",
                query=query,
                accumulated=accumulated[: ctx.primary],
                target_sources=gc.target_sources,
                synthesis_anchor=synthesis_anchor_g,
            )

        response = _research_config.invoke_with_fallback(
            gc.model,
            make_family_caller(invoke, Family.GEMINI),
            prompt,
            timeout_s=tc.gemini_call_s,
            node_name="gemini_research",
            cli_retries=cfg.retries.cli_timeout_retries,
        )

        if not response.success:
            log.warning(
                "gemini_research_pass_failed",
                msg=f"  [gemini_research] Pass {i + 1} failed: {response.error}",
                pass_number=i + 1,
                error=response.error,
            )
            stats["gemini_error"] = response.error
            break

        accumulated += f"\n\n## Gemini Pass {i + 1}\n{response.content}"
        stats["gemini_model"] = response.model
        log.info(
            "gemini_research_pass",
            msg=(
                f"  [gemini_research] Pass {i + 1}: {len(response.content)} chars from {response.model}"
            ),
            pass_number=i + 1,
            content_len=len(response.content),
            model=response.model,
        )

        # deep-research (Interactions API) already does internal gap-filling — one pass is enough
        from aido.gemini.client import _DEEP_RESEARCH_ALIASES

        if (response.model or "").split(":")[0] in _DEEP_RESEARCH_ALIASES or "deep-research" in (
            response.model or ""
        ):
            stats["gemini_deep_research"] = True
            log.info(
                "gemini_research_single_pass",
                msg="  [gemini_research] deep-research complete — skipping gap-fill passes",
            )
            break

    stats["gemini_passes"] = gemini_passes

    if not accumulated:
        if gemini_passes == 0:
            return {"gemini_findings": "", "run_stats": stats}
        _backends.log_node_io(
            "gemini_research",
            prompt,
            "[all passes failed]",
            model=response.model if response else "",
            loop=loop,
        )
        return {
            "gemini_findings": "[Gemini error: all passes failed]",
            "run_stats": stats,
        }

    _backends.log_node_io(
        "gemini_research",
        prompt,
        accumulated,
        model=stats.get("gemini_model", ""),
        loop=loop,
        extra={"passes": gemini_passes, "chars": len(accumulated)},
    )

    # E1: Summarize into scratchpad if enabled (best-effort — never blocks pipeline)
    result: dict = {"gemini_findings": accumulated, "run_stats": stats}
    _overrides_g = state.get("config_overrides") or {}
    if cfg.extensions.scratchpad and _overrides_g.get("extensions_enabled") is not False:
        try:
            entry = _summarize_to_scratchpad(accumulated, cfg, worker_name="gemini", invoke=invoke)
            result["scratchpad"] = {"gemini": entry}
            log.info(
                "gemini_research_scratchpad",
                msg=(
                    f"  [gemini_research] Scratchpad: confidence={entry['confidence']:.2f}, "
                    f"{len(entry['key_findings'])} findings"
                ),
                confidence=entry["confidence"],
                key_findings=len(entry["key_findings"]),
            )
        except Exception as e:  # noqa: BLE001 - scratchpad must not block research
            log.warning(
                "gemini_research_scratchpad_failed",
                msg=f"  [gemini_research] Scratchpad failed (non-fatal): {e}",
                error=str(e),
            )

    return result


def merge_findings_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Synthesize research with citation-preserving cap and convergence detection.

    Enhancements over stable merge_findings_node:
    - Graduated synthesis input cap (50K normal / 100K deep)
    - Citation-preserving summarization of older sections
    - Growth-rate convergence detection (P2.3)
    """
    loop = state.get("current_loop", 1)
    log.debug("node_entry", graph="research", node="merge_findings", loop=loop)
    p = _backends.get_active_progress()
    if p:
        p.progress("research", "synthesis", detail=f"loop {loop}")

    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    style = _prompt_style_instructions(cfg)
    claude_findings = state.get("claude_findings", "")
    gemini_findings = state.get("gemini_findings", "")
    prev_history = state.get("loop_history", "")
    report_content = state.get("report_content", "")
    report_path = state.get("report_path", "")
    prev_report_len = len(report_content)

    # Dual-mode guard
    is_dual = cfg.mode == MODE_DUAL

    def _is_error(text: str) -> bool:
        t = (text or "").strip()
        return not t or (t.startswith("[") and "error" in t.lower())

    if is_dual:
        claude_failed = _is_error(claude_findings)
        gemini_failed = _is_error(gemini_findings)
        if claude_failed or gemini_failed:
            failed = []
            if claude_failed:
                failed.append("Claude")
            if gemini_failed:
                failed.append("Gemini")
            error_msg = (
                f"[Synthesis aborted] Dual mode requires both researchers to succeed. "
                f"Failed: {', '.join(failed)}."
            )
            log.error(
                "synthesis_aborted",
                msg=f"  [synthesis] {error_msg}",
                failed=failed,
            )
            return {"merged_report": error_msg, "current_loop": loop + 1}

    # P1.1: Apply graduated synthesis cap
    cap = cfg.synthesis.input_cap
    if report_content and cap > 0:
        report_content = _cap_report_for_synthesis(report_content, cap, cfg, invoke=invoke)

    history_section = ""
    if prev_history:
        history_section = (
            f"\n\n## Previous Findings (Loops 1-{loop - 1})\n"
            f"{prev_history[:CTX_HISTORY]}\n\n"
            f"Integrate the new findings below with the previous research. "
            f"Do not repeat what's already covered — focus on NEW insights, "
            f"filled gaps, and refined recommendations.\n"
        )

    # E5: MoA confidence-weighted aggregation
    scratchpad = state.get("scratchpad") or {}
    iew_weights_out: dict = {}
    _overrides_m = state.get("config_overrides") or {}
    if cfg.extensions.iew_voting and scratchpad and _overrides_m.get("moa_enabled") is not False:
        claude_sp = scratchpad.get("claude", {})
        gemini_sp = scratchpad.get("gemini", {})
        conf_c = float(claude_sp.get("confidence", 0.5))
        conf_g = float(gemini_sp.get("confidence", 0.5))
        w_c, w_g = _moa_weights(conf_c, conf_g)
        iew_weights_out = {"claude": round(w_c, 4), "gemini": round(w_g, 4)}
        log.info(
            "synthesis_moa_weights",
            msg=(
                f"  [synthesis] MoA weights — claude: {w_c:.2f}, gemini: {w_g:.2f} "
                f"(conf: {conf_c:.2f}/{conf_g:.2f})"
            ),
            claude_weight=w_c,
            gemini_weight=w_g,
            claude_confidence=conf_c,
            gemini_confidence=conf_g,
        )

    # Build findings section
    has_gemini = bool(gemini_findings and gemini_findings.strip())
    if has_gemini:
        weight_hint = ""
        if iew_weights_out:
            w_c = iew_weights_out["claude"]
            w_g = iew_weights_out["gemini"]
            weight_hint = (
                f"\nNOTE: Source 1 confidence weight: {w_c:.2f}; "
                f"Source 2 confidence weight: {w_g:.2f}. "
                f"Weight higher-confidence findings more strongly when they conflict.\n"
            )
        findings_section = (
            f"## New Findings — Source 1 (Claude — Loop {loop})\n{claude_findings}\n\n"
            f"## New Findings — Source 2 (Gemini — Loop {loop})\n{gemini_findings}"
            + (f"\n{weight_hint}" if weight_hint else "")
        )
        source_desc = "two researchers"
    else:
        findings_section = f"## Research Findings (Claude — Loop {loop})\n{claude_findings}"
        source_desc = "the researcher"

    synthesis_anchor_m = f"{style['synthesis_anchor']}\n\n" if style.get("synthesis_anchor") else ""
    if report_content:
        citation_m = f"{style['citation']}\n\n" if style["citation"] else ""
        # In --refine mode the user expects overwrite-on-contradiction and a
        # single consolidated structure. The default merge_findings_update
        # template forbids removal ("Do NOT shrink or remove existing content")
        # which causes duplicate H2 sections when the synthesis stacks new
        # findings above the prior. merge_findings_refine relaxes that rule
        # specifically for refine runs.
        merge_template = (
            "merge_findings_refine" if state.get("refine_mode") else "merge_findings_update"
        )
        prompt = load_prompt(
            merge_template,
            source_desc=source_desc,
            citation=citation_m,
            report_content=report_content,
            history_section=history_section,
            findings_section=findings_section,
            synthesis_anchor=synthesis_anchor_m,
        )
    else:
        synthesis_verb = (
            "Synthesize these research reports" if has_gemini else "Organize this research"
        )
        citation_m = f"\n{style['citation']}\n" if style["citation"] else ""
        prompt = load_prompt(
            "merge_findings_new",
            synthesis_verb=synthesis_verb,
            citation=citation_m,
            history_section=history_section,
            findings_section=findings_section,
            synthesis_anchor=synthesis_anchor_m,
        )

    synthesis_timeout = cfg.timeouts.synthesis_call_s or cfg.timeouts.claude_call_s
    response = _retry_claude_call(
        cfg.synthesis.model,
        prompt,
        node_name="synthesis",
        retries=cfg.retries.claude_synthesis,
        timeout_s=synthesis_timeout,
        max_turns=1,
        effort=cfg.claude_thinking.synthesis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.synthesis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        _backends.log_node_io(
            "synthesis", prompt, f"[error] {response.error}", model=response.model, loop=loop
        )
        return {"merged_report": f"[Synthesis error: {response.error}]"}

    synthesis = response.content
    stats = dict(state.get("run_stats") or {})

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "merge_findings",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )
    stats["synthesis_model"] = response.model

    # Size regression guard (from research-x)
    orig_report = state.get("report_content", "")
    regression_threshold = cfg.synthesis.size_regression_threshold
    if orig_report and len(synthesis) < len(orig_report) * regression_threshold:
        log.warning(
            "synthesis_size_regression",
            msg=(
                f"\n  [synthesis] SIZE REGRESSION BLOCKED: new synthesis ({len(synthesis)} chars) "
                f"is <50% of previous report ({len(orig_report)} chars). "
                f"Keeping previous report and advancing to next loop.\n"
            ),
            new_len=len(synthesis),
            prev_len=len(orig_report),
            threshold=regression_threshold,
        )
        return {
            "merged_report": orig_report,
            "report_content": orig_report,
            "loop_history": state.get("loop_history", ""),
            "current_loop": loop + 1,
            "run_stats": stats,
        }

    _backends.log_node_io(
        "synthesis",
        prompt,
        synthesis,
        model=response.model,
        loop=loop,
        extra={"has_gemini": has_gemini, "chars": len(synthesis)},
    )

    # P2.3: Convergence detection
    conv_threshold = cfg.synthesis.convergence_threshold
    if prev_report_len > 0 and _check_convergence(prev_report_len, len(synthesis), conv_threshold):
        log.info(
            "synthesis_convergence",
            msg=(
                f"  [synthesis] CONVERGENCE: report grew <5% "
                f"({prev_report_len} → {len(synthesis)} chars). "
                f"Further loops unlikely to add value."
            ),
            prev_len=prev_report_len,
            new_len=len(synthesis),
            threshold=conv_threshold,
        )
        stats["converged"] = True

    # Append run details
    from aido.cli_backends import get_active_tracker

    run_details = _build_loop_run_details(loop, stats, get_active_tracker())
    report_with_details = synthesis
    if run_details:
        marker = "\n---\n\n## Run History"
        if marker in report_with_details:
            report_with_details = report_with_details[: report_with_details.index(marker)]
        report_with_details += f"\n{run_details}"

    # Write report to disk
    if report_path:
        try:
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_with_details)
            # Fix markdown lint issues
            from aido.cli_backends import fix_markdown_lint

            fix_markdown_lint(report_path)
            log.info(
                "report_updated",
                msg=f"\n--- Report updated: {report_path} ({len(report_with_details)} chars) ---\n",
                report_path=report_path,
                report_len=len(report_with_details),
            )
        except OSError as e:
            log.error(
                "report_write_failed",
                msg=f"\n[Warning] Failed to write report: {e}\n",
                error=str(e),
            )

    # Summarize loop history. D6(b): config_overrides["max_rounds"] caps remaining iterations.
    _overrides_l = state.get("config_overrides") or {}
    max_loops = _overrides_l.get("max_rounds") or state.get("max_loops", 2)
    if loop < max_loops:
        new_history = _summarize_history(
            prev_history, synthesis, loop, cfg, backend=_backend, invoke=invoke
        )
    else:
        if prev_history:
            new_history = (
                prev_history + f"\n\n---\n\n## Loop {loop} Synthesis\n{synthesis[:CTX_TERTIARY]}"
            )
        else:
            new_history = f"## Loop {loop} Synthesis\n{synthesis[:CTX_TERTIARY]}"
        new_history = _backends.trim_history(new_history, max_chars=cfg.context.max_history)

    # Cap state size — full report is on disk (report_path), only keep a summary
    # in graph state to reduce checkpoint serialization load. 20K chars is enough
    # for downstream gap analysis prompts without bloating the checkpoint.
    state_report = synthesis[:20000] if len(synthesis) > 20000 else synthesis

    out = {
        "merged_report": state_report,
        "report_content": state_report,  # capped — safety net reads from report_path on disk
        "loop_history": new_history,
        "current_loop": loop + 1,
        "run_stats": stats,
        "converged": bool(stats.get("converged")),
    }
    if iew_weights_out:
        out["iew_weights"] = iew_weights_out
    if token_log:
        out["token_usage_log"] = token_log
    return out


# ---------------------------------------------------------------------------
# Gap analysis
# ---------------------------------------------------------------------------


def gap_analysis_node(state: ResearchState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Review synthesis for weak claims and generate a refined research query.

    Only runs at deep depth when time budget allows. Produces a merged_search_prompt
    that directs the next research loop to fill identified gaps.
    """
    log.debug(
        "node_entry", graph="research", node="gap_analysis", loop=state.get("current_loop", 1)
    )
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    # D6(b): config_overrides["gap_analysis_enabled"] = False disables mid-run.
    overrides = state.get("config_overrides") or {}
    if overrides.get("gap_analysis_enabled") is False:
        return {}
    synthesis = state.get("merged_report", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    if not synthesis:
        return {}

    p = _backends.get_active_progress()
    if p:
        p.progress("gap_analysis", "analyzing", detail=f"reviewing loop {loop - 1} synthesis")

    style = _prompt_style_instructions(cfg)
    citation_instruction = ""
    if style["citation"]:
        citation_instruction = (
            f"\n- Flag any claims that lack source citations as potential gaps.\n"
            f"- {style['citation']}\n"
        )

    perspectives_claude = (
        "1. **Skeptic** — Which claims lack evidence? Which sources are weak or missing? "
        "What assertions would not survive peer review?\n"
        "2. **Practitioner** — What's missing for someone actually implementing this? "
        "Are there practical tradeoffs, edge cases, or integration concerns not covered?\n"
        "3. **Contrarian** — What alternative approaches were ignored? What assumptions "
        "go unchallenged? What would someone who disagrees with the conclusions say?"
    )
    format_section_claude = (
        "Format:\n"
        "## Gap Analysis\n\n"
        "### Skeptic Perspective\n(bullet points with severity ratings)\n\n"
        "### Practitioner Perspective\n(bullet points with severity ratings)\n\n"
        "### Contrarian Perspective\n(bullet points with severity ratings)\n\n"
        "## Refined Query\n"
        "(the specific research query for the next pass, with exact search terms)"
    )
    prompt = load_prompt(
        "gap_analysis",
        query=query,
        report=synthesis[: cfg.synthesis.gap_analysis_input_cap],
        perspectives=perspectives_claude,
        citation_instruction=citation_instruction,
        format_section=format_section_claude,
    )

    response = _retry_claude_call(
        cfg.synthesis.model,
        prompt,
        node_name="gap_analysis",
        retries=cfg.retries.claude_gap_analysis,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=2,
        effort=cfg.claude_thinking.gap_analysis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.gap_analysis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        log.error(
            "gap_analysis_failed",
            msg=f"  [gap_analysis] Failed: {response.error}",
            error=response.error,
        )
        return {}

    content = response.content.strip()
    log.info(
        "gap_analysis_complete",
        msg=f"  [gap_analysis] Analysis: {len(content)} chars ({response.model})",
        content_len=len(content),
        model=response.model,
    )
    _backends.log_node_io("gap_analysis", prompt, content, model=response.model, loop=loop)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "gap_analysis",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )

    # Extract refined query from the response
    refined = ""
    if "## Refined Query" in content:
        refined = content.split("## Refined Query", 1)[1].strip()
    elif "Refined Query" in content:
        refined = content.split("Refined Query", 1)[1].strip()

    if not refined:
        refined = content  # Use full analysis as context

    return {
        "merged_search_prompt": refined,
        "claude_gap_prompt": content,
        "token_usage_log": token_log,
    }


def gap_analysis_gemini_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Gemini independently identifies gaps in the research report.

    Runs in parallel with gap_analysis_node (Claude) when dual gap analysis
    is enabled. Uses the same multi-perspective prompt but with Gemini's
    independent analysis. Results merge in merge_gap_analysis_node.
    """
    cfg = _get_research_config(state)
    synthesis = state.get("merged_report", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    if not synthesis:
        return {"gemini_gap_prompt": ""}

    p = _backends.get_active_progress()
    if p:
        p.progress("gap_analysis", "gemini", detail=f"Gemini reviewing loop {loop - 1}")

    style = _prompt_style_instructions(cfg)
    citation_instruction = ""
    if style["citation"]:
        citation_instruction = (
            f"\n- Flag any claims that lack source citations as potential gaps.\n"
            f"- {style['citation']}\n"
        )

    perspectives_gemini = (
        "1. **Skeptic** — Which claims lack evidence? Which sources are weak?\n"
        "2. **Practitioner** — What's missing for implementation? Edge cases? Tradeoffs?\n"
        "3. **Contrarian** — What alternatives were ignored? What assumptions go unchallenged?"
    )
    format_section_gemini = (
        "Format:\n"
        "## Gap Analysis\n(bullet points with severity ratings per perspective)\n\n"
        "## Refined Query\n(specific research query with exact search terms)"
    )
    prompt = load_prompt(
        "gap_analysis",
        query=query,
        report=synthesis[: cfg.synthesis.gap_analysis_input_cap],
        perspectives=perspectives_gemini,
        citation_instruction=citation_instruction,
        format_section=format_section_gemini,
    )

    response = _research_config.invoke_with_fallback(
        cfg.gemini_researcher.model,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.timeouts.gemini_call_s,
        node_name="gap_analysis/gemini",
        cli_retries=cfg.retries.cli_timeout_retries,
    )

    if not response.success:
        log.error(
            "gap_analysis_gemini_failed",
            msg=f"  [gap_analysis/gemini] Failed: {response.error}",
            error=response.error,
        )
        return {"gemini_gap_prompt": ""}

    content = response.content.strip()
    log.info(
        "gap_analysis_gemini_complete",
        msg=f"  [gap_analysis/gemini] Analysis: {len(content)} chars ({response.model})",
        content_len=len(content),
        model=response.model,
    )
    _backends.log_node_io("gap_analysis_gemini", prompt, content, model=response.model, loop=loop)

    return {"gemini_gap_prompt": content}


def gap_analysis_second_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Second-pass Claude gap analysis for dual-Claude mode (gap_analysis.second_model: claude).

    Independent second perspective using Claude, for when Gemini is unavailable.
    Writes to gemini_gap_prompt so merge_gap_analysis_node treats it as the second analyst.
    """
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    synthesis = state.get("merged_report", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    if not synthesis:
        return {"gemini_gap_prompt": ""}

    p = _backends.get_active_progress()
    if p:
        p.progress(
            "gap_analysis", "second pass", detail=f"independent Claude review loop {loop - 1}"
        )

    style = _prompt_style_instructions(cfg)
    citation_instruction = ""
    if style["citation"]:
        citation_instruction = (
            f"\n- Flag any claims that lack source citations as potential gaps.\n"
            f"- {style['citation']}\n"
        )

    prompt = load_prompt(
        "gap_analysis_second",
        query=query,
        report=synthesis[: cfg.synthesis.gap_analysis_input_cap],
        citation_instruction=citation_instruction,
    )

    response = _retry_claude_call(
        cfg.synthesis.model,
        prompt,
        node_name="gap_analysis_second",
        retries=cfg.retries.claude_gap_analysis,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=2,
        effort=cfg.claude_thinking.gap_analysis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.gap_analysis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        log.error(
            "gap_analysis_second_failed",
            msg=f"  [gap_analysis_second] Failed: {response.error}",
            error=response.error,
        )
        return {"gemini_gap_prompt": ""}

    content = response.content.strip()
    log.info(
        "gap_analysis_second_complete",
        msg=f"  [gap_analysis_second] Analysis: {len(content)} chars ({response.model})",
        content_len=len(content),
        model=response.model,
    )
    _backends.log_node_io("gap_analysis_second", prompt, content, model=response.model, loop=loop)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "gap_analysis_second",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )

    return {"gemini_gap_prompt": content, "token_usage_log": token_log}


def merge_gap_analysis_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Merge Claude and Gemini gap analyses into a unified refined query.

    Deduplicates gaps, prioritizes by severity, and produces a focused
    merged_search_prompt that targets the most critical gaps from both analyses.
    Falls back to Claude-only gaps if Gemini analysis is empty.
    """
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    claude_gaps = state.get("claude_gap_prompt", "")
    gemini_gaps = state.get("gemini_gap_prompt", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    # Fallback: if only one analysis succeeded, use it directly
    if not gemini_gaps and claude_gaps:
        refined = ""
        if "## Refined Query" in claude_gaps:
            refined = claude_gaps.split("## Refined Query", 1)[1].strip()
        return {"merged_search_prompt": refined or claude_gaps}
    if not claude_gaps and gemini_gaps:
        refined = ""
        if "## Refined Query" in gemini_gaps:
            refined = gemini_gaps.split("## Refined Query", 1)[1].strip()
        return {"merged_search_prompt": refined or gemini_gaps}
    if not claude_gaps and not gemini_gaps:
        return {}

    p = _backends.get_active_progress()
    if p:
        p.progress("gap_analysis", "merging", detail="merging Claude + Gemini gaps")

    # Include cross-review content if available (deep mode)
    cross_review_section = ""
    claude_review = state.get("claude_cross_review", "")
    gemini_review = state.get("gemini_cross_review", "")
    if claude_review or gemini_review:
        cross_review_section = "\n\n## Cross-Review (each reviewer critiqued the other)\n"
        if claude_review:
            cross_review_section += f"\n### Claude's Review of Gemini's Gaps\n{claude_review}\n"
        if gemini_review:
            cross_review_section += f"\n### Gemini's Review of Claude's Gaps\n{gemini_review}\n"

    prompt = load_prompt(
        "merge_gap_analysis",
        query=query,
        claude_gaps=claude_gaps,
        gemini_gaps=gemini_gaps,
        cross_review_section=cross_review_section,
    )

    response = _retry_claude_call(
        cfg.synthesis.merge_model if hasattr(cfg.synthesis, "merge_model") else cfg.synthesis.model,
        prompt,
        node_name="merge_gap_analysis",
        retries=1,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=2,
        effort=cfg.claude_thinking.gap_analysis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.gap_analysis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        # Fallback: use Claude's gaps
        refined = ""
        if "## Refined Query" in claude_gaps:
            refined = claude_gaps.split("## Refined Query", 1)[1].strip()
        return {"merged_search_prompt": refined or claude_gaps}

    content = response.content.strip()
    log.info(
        "merge_gap_analysis_complete",
        msg=f"  [merge_gap_analysis] Merged: {len(content)} chars ({response.model})",
        content_len=len(content),
        model=response.model,
    )
    _backends.log_node_io("merge_gap_analysis", prompt, content, model=response.model, loop=loop)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "merge_gap_analysis",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )

    # Extract refined query
    refined = ""
    if "## Refined Query" in content:
        refined = content.split("## Refined Query", 1)[1].strip()
    if not refined:
        refined = content

    out: dict = {"merged_search_prompt": refined, "token_usage_log": token_log}

    # E3: SPRT early stopping — check if adversarial rounds have converged
    history = list(state.get("sprt_challenge_history") or [])
    if history and cfg.extensions.sprt and cfg.sprt.enabled and _check_sprt_stop(history, cfg.sprt):
        log.info(
            "sprt_convergence",
            msg=(
                f"  [SPRT] Convergence detected — challenge history: {history}. "
                f"Stopping adversarial rounds early."
            ),
            challenge_history=history,
        )
        out["converged"] = True

    return out


# ---------------------------------------------------------------------------
# Cross-review nodes
# ---------------------------------------------------------------------------


def cross_review_claude_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Claude adversarial critic — challenges Gemini's gap analysis findings (E2).

    Runs in deep mode when cross_review or adversarial_critic extension is enabled.
    Uses adversarial framing per E2 design: challenge every claim, find blind spots.
    Returns structured JSON with challenge_count for SPRT (E3).
    """
    cfg = _get_research_config(state)
    _backend = make_backend(cfg.backend)
    gemini_gaps = state.get("gemini_gap_prompt", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    if not gemini_gaps:
        return {"claude_cross_review": ""}

    p = _backends.get_active_progress()
    if p:
        p.progress(
            "gap_analysis",
            "adversarial_critic_claude",
            detail="Claude challenging Gemini's findings",
        )

    # E2: Model priority: mid-run override → stage2_critics.model → adversarial_critic_model → synthesis.model
    overrides = state.get("config_overrides") or {}
    raw_cfg = state.get("research_config") or {}
    stage2_model = raw_cfg.get("stage2_critics", {}).get("model")
    critic_model = (
        overrides.get("adversarial_model")
        or stage2_model
        or cfg.adversarial_critic_model
        or cfg.synthesis.model
    )

    # E2: Adversarial framing — challenger role, not collaborative review
    prompt = load_prompt(
        "cross_review",
        skeptic_note=" in the following gap analysis.\nBe skeptical of every claim that lacks a direct citation. ",
        query=query,
        target_model="Gemini",
        target_gaps=gemini_gaps,
        json_intro="Return ONLY valid JSON with this exact schema:",
    )

    response = _retry_claude_call(
        critic_model,
        prompt,
        node_name="adversarial_critic_claude",
        retries=1,
        timeout_s=cfg.timeouts.claude_call_s,
        max_turns=2,
        effort=cfg.claude_thinking.gap_analysis,
        backend=_backend,
        api_budget_tokens=cfg.claude_api.thinking.gap_analysis,
        api_max_tokens=cfg.claude_api.max_tokens,
        invoke=invoke,
    )

    if not response.success:
        return {"claude_cross_review": ""}

    content = response.content.strip()
    # Parse challenge_count for SPRT; store raw content for merge
    challenge_count = 0
    try:
        raw = content
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1].lstrip("json").strip()
        parsed = _json.loads(raw)
        challenge_count = int(parsed.get("challenge_count", len(parsed.get("findings", []))))
    except Exception:  # noqa: BLE001, S110 - optional challenge metadata is best-effort
        pass

    log.info(
        "adversarial_critic_claude",
        msg=f"  [adversarial_critic/claude] {challenge_count} challenges ({response.model})",
        challenge_count=challenge_count,
        model=response.model,
    )
    _backends.log_node_io("cross_review_claude", prompt, content, model=response.model, loop=loop)

    token_log = []
    if response.usage:
        token_log.append(
            {
                "node": "cross_review_claude",
                "model": response.model,
                "input_tokens": response.usage.get("input_tokens", 0),
                "output_tokens": response.usage.get("output_tokens", 0),
            }
        )
    return {
        "claude_cross_review": content,
        "sprt_challenge_history": [challenge_count],
        "token_usage_log": token_log,
    }


def cross_review_gemini_node(
    state: ResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Gemini adversarial critic — challenges Claude's gap analysis findings (E2).

    Runs in deep mode when cross_review or adversarial_critic extension is enabled.
    Uses adversarial framing per E2 design. Returns structured JSON with challenge_count.
    """
    cfg = _get_research_config(state)
    claude_gaps = state.get("claude_gap_prompt", "")
    query = state.get("research_prompt", "")
    loop = state.get("current_loop", 1)

    if not claude_gaps:
        return {"gemini_cross_review": ""}

    p = _backends.get_active_progress()
    if p:
        p.progress(
            "gap_analysis",
            "adversarial_critic_gemini",
            detail="Gemini challenging Claude's findings",
        )

    # E2: Adversarial framing for Gemini critic
    prompt = load_prompt(
        "cross_review",
        skeptic_note=" Be skeptical. ",
        query=query,
        target_model="Claude",
        target_gaps=claude_gaps,
        json_intro="Return ONLY valid JSON:",
    )

    response = _research_config.invoke_with_fallback(
        cfg.gemini_researcher.model,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.timeouts.gemini_call_s,
        node_name="adversarial_critic_gemini",
        cli_retries=cfg.retries.cli_timeout_retries,
    )

    if not response.success:
        return {"gemini_cross_review": ""}

    content = response.content.strip()
    challenge_count = 0
    try:
        raw = content
        if raw.startswith("```"):
            raw = raw.split("```", 2)[1].lstrip("json").strip()
        parsed = _json.loads(raw)
        challenge_count = int(parsed.get("challenge_count", len(parsed.get("findings", []))))
    except Exception:  # noqa: BLE001, S110 - optional challenge metadata is best-effort
        pass

    log.info(
        "adversarial_critic_gemini",
        msg=f"  [adversarial_critic/gemini] {challenge_count} challenges ({response.model})",
        challenge_count=challenge_count,
        model=response.model,
    )
    _backends.log_node_io("cross_review_gemini", prompt, content, model=response.model, loop=loop)
    return {"gemini_cross_review": content, "sprt_challenge_history": [challenge_count]}


# ---------------------------------------------------------------------------
# Commit node
# ---------------------------------------------------------------------------


def _commit_goto(state: ResearchState) -> str:
    """Determine routing after commit: write_to_jira or END."""
    return "write_to_jira" if state.get("jira_key") else END


# TASK-0: a non-zero `git commit` is benign when git reports there was nothing to
# commit (the doc is unchanged since the last commit, or an idempotent re-run). git
# writes this to STDOUT with returncode 1 and an empty STDERR, so it must be matched
# on the combined output. Anything else (pre-commit-hook rejection, git error) is a
# real failure.
_BENIGN_COMMIT_MARKERS = (
    "nothing to commit",
    "nothing added to commit",
    "working tree clean",
)


def _is_benign_commit_skip(stdout: str, stderr: str) -> bool:
    """True when a non-zero git-commit result is a benign 'nothing to commit'."""
    blob = f"{stdout or ''}\n{stderr or ''}".lower()
    return any(marker in blob for marker in _BENIGN_COMMIT_MARKERS)


def _commit_provenance_appendix(report_path: str, state: ResearchState, regions: list) -> None:
    """Render the validated provenance ledger into the doc + persist the sidecar (T-09).

    - Writes the full ledger (incl. dropped history) to ``<doc>.provenance.jsonl``.
    - Renders a claim→verdict→source→quote table into the ``appendix_provenance``
      region, with a mandatory relative hyperlink to that sidecar (D7).
    - Commit-path guard: if the doc predates research-1.1.0 and lacks the region,
      upgrade it in place first so ``write_region`` doesn't raise RegionNotFound.

    No-op when provenance is disabled or there are no validated entries.
    """
    cfg = _get_research_config(state)
    if not cfg.provenance.enabled:
        return
    ledger = state.get("provenance_ledger") or []
    if not any(e.get("verdict") for e in ledger):
        return

    from aido.doc_contract import write_region
    from aido.research.provenance import render_provenance_appendix
    from aido.research.provenance_sidecar import save_sidecar, sidecar_path

    # Persist the sidecar (full ledger, including dropped history) + link to it.
    save_sidecar(report_path, ledger)
    # Relative path from the doc's directory to the sidecar (same dir → bare name).
    sidecar_href = os.path.relpath(sidecar_path(report_path), os.path.dirname(report_path) or ".")

    # Guard: ensure the appendix_provenance region exists (upgrade 1.0.0 docs).
    if not any(getattr(r, "name", "") == "appendix_provenance" for r in regions):
        from aido.cli_doc_contract import _upgrade_research_to_1_1_0

        with open(report_path, encoding="utf-8") as fh:
            raw = fh.read()
        upgraded, _msg = _upgrade_research_to_1_1_0(raw)
        if upgraded:
            with open(report_path, "w", encoding="utf-8") as fh:
                fh.write(upgraded)
            log.info("provenance_appendix_region_added", report_path=report_path)
        else:
            log.warning("provenance_appendix_region_missing", report_path=report_path)
            return

    content = render_provenance_appendix(ledger, sidecar_href)
    write_region(
        report_path,
        "appendix_provenance",
        content,
        mode="refine" if state.get("refine_mode") else "update",
        doc_kind="research",
    )
    log.info("provenance_appendix_written", entries=len(ledger), sidecar=sidecar_href)


_RUN_HEADING_RE = re.compile(r"^###\s+Run\s+(\d+)\b", re.MULTILINE)


def _next_run_number(existing_run_history: str, fallback_loop: int = 1) -> int:
    prior = [int(n) for n in _RUN_HEADING_RE.findall(existing_run_history or "")]
    if prior:
        return max(prior) + 1
    return max(1, int(fallback_loop or 1))


def _clean_query_summary(query: str, max_len: int = 100) -> str:
    lines = [re.sub(r"^#{1,6}\s+", "", ln.strip()) for ln in (query or "").splitlines()]
    collapsed = " ".join(ln for ln in lines if ln)
    return collapsed[:max_len]


def commit_report_node(state: ResearchState) -> Command[Literal["write_to_jira", "__end__"]]:
    """Auto-commit the research report with provenance metadata.

    Appends a Run History entry to the report, then git-adds and commits.
    Non-blocking: commit failure logs a warning but doesn't fail the graph.
    Routes to write_to_jira if jira_key is set, otherwise END.
    """
    # D1 trigger (c): push CC events before cost summary so platform integration has current data
    push_cc_events_async(aido_run_id=state.get("jira_key") or None)

    # Build reflect_output cost summary from token_usage_log
    token_log = state.get("token_usage_log") or []
    reflect_output = ""
    if token_log:
        total_in = sum(e.get("input_tokens", 0) for e in token_log)
        total_out = sum(e.get("output_tokens", 0) for e in token_log)
        model_counts: dict[str, int] = {}
        for e in token_log:
            m = e.get("model", "?")
            model_counts[m] = model_counts.get(m, 0) + 1
        model_breakdown = ", ".join(f"{m}×{c}" for m, c in sorted(model_counts.items()))
        claude_tier = state.get("claude_quota_tier", "UNKNOWN")
        reflect_output = (
            "\n──────────────────────────────────────────\n"
            f"Token usage: {total_in:,} in / {total_out:,} out\n"
            f"Models: {model_breakdown}\n"
            f"Budget status: Claude {claude_tier}\n"
            "──────────────────────────────────────────"
        )
        log.info(
            "commit_report_reflect",
            msg=reflect_output,
            total_in=total_in,
            total_out=total_out,
            model_breakdown=model_breakdown,
            claude_tier=claude_tier,
        )

        # TASK-0 T-05: surface fresh-fetch count so a zero-retrieval refine is visible
        # at a glance and can never read as a clean success. fetched_sources accumulates
        # across the run via the state reducer; a refine that retrieved nothing shows 0.
        # Gated on token_log (a real run always logs tokens) so the no-activity contract
        # — empty reflect_output when there is no token usage — is preserved.
        fresh_fetches = len(state.get("fetched_sources") or [])
        reflect_output += f"\nFresh fetches this run: {fresh_fetches}"
        # TASK-0: surface the full per-run retrieval breakdown (fetches / searches /
        # errors) in the run-summary block so a zero- or error-heavy retrieval run is
        # visible at a glance, not just the fetch count.
        rstats = state.get("retrieval_stats") or {}
        n_fetches = rstats.get("fetches", 0)
        n_searches = rstats.get("searches", 0)
        n_errors = rstats.get("errors", 0)
        reflect_output += (
            f"\nRetrieval this run: {n_fetches} fetches, {n_searches} searches, {n_errors} errors"
        )
        log.info(
            "commit_report_fresh_fetches",
            fresh_fetches=fresh_fetches,
            retrieval_fetches=n_fetches,
            retrieval_searches=n_searches,
            retrieval_errors=n_errors,
            refine=bool(state.get("refine_mode")),
        )

        # TASK-0 T-06: run-end starvation health check (retrieval vs distinct ledger
        # URLs) + surface any T-05 fetch-error tags. Lazy import avoids a graphs_research
        # ↔ nodes.research import cycle.
        from aido.graphs_research import check_retrieval_ledger_health

        health = check_retrieval_ledger_health(
            rstats,
            state.get("provenance_ledger") or [],
            state.get("citation_downgrades") or [],
        )
        if health["starved"] or health["fetch_error_tags"]:
            reflect_output += (
                f"\nLedger health: {health['ledger_urls']} distinct ledger URLs "
                f"from {health['retrievals']} retrievals"
                + (
                    f", {health['fetch_error_tags']} fetch-error tags"
                    if health["fetch_error_tags"]
                    else ""
                )
                + (" — STARVED (follow up)" if health["starved"] else "")
            )

    _record_usage(state=dict(state), token_log=token_log)

    p = _backends.get_active_progress()
    if p:
        p.progress("research", "commit", detail="committing report")
    import datetime

    report_path = state.get("report_path", "")
    if not report_path:
        return Command(goto=_commit_goto(state), update={"reflect_output": reflect_output})

    registry_id = state.get("registry_id", "")

    # TASK-0: synthesis write goes through write_region(). Markered docs only
    # — marker-less docs raise RegionMarkersAbsent with the escalating fix
    # message that points the caller at `aido migrate-doc/migrate-docs/
    # migrate-all-projects`. Frontmatter mutations use update_frontmatter_field
    # instead of the prior inline re.sub() calls.
    from aido.doc_contract import (
        update_frontmatter_field,
        write_region,
    )

    synthesis = state.get("merged_report") or state.get("claude_findings") or ""
    if synthesis and not _is_error_content(synthesis):
        if not os.path.exists(report_path):
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(synthesis)
        else:
            import datetime as _dt

            run_date = _dt.datetime.now(_dt.UTC).date().isoformat()
            # D17: a --refine run MERGES (augment — supersede/append/preserve
            # sections + carry footnote defs) instead of wholesale-overwriting; a plain
            # re-run uses "update". Both run through the regression guard so a refine can
            # never silently shrink/drop content (config-driven threshold + override).
            _rc = state.get("research_config") or {}
            _guard_cfg = (_rc.get("refine") or {}).get("shrink_guard") or {}
            mode_str = "merge" if state.get("refine_mode") else "update"
            # No bare-overwrite safety net — write_region raises on unmarked
            # docs (RegionMarkersAbsent with the escalating fix message) or
            # malformed markers. Per TASK-0 fail-loud: surface the error,
            # do not silently corrupt the doc.
            write_region(
                report_path,
                "body",
                synthesis,
                mode=mode_str,
                doc_kind="research",
                shrink_guard=_guard_cfg.get("enabled", True),
                max_shrink_pct=_guard_cfg.get("max_shrink_pct", 0.40),
                allow_shrink=bool(state.get("allow_shrink")),
            )
            update_frontmatter_field(report_path, "status", "complete")
            update_frontmatter_field(report_path, "source", f"opus-{run_date}")
            if registry_id:
                update_frontmatter_field(
                    report_path, "registry_id", registry_id, insert_after="source"
                )
    elif not os.path.exists(report_path):
        # No synthesis and file doesn't exist — nothing to commit.
        return Command(goto=_commit_goto(state), update={"reflect_output": reflect_output})

    cfg = _get_research_config(state)
    stats = state.get("run_stats") or {}
    query = state.get("merged_search_prompt") or state["research_prompt"]
    loop = state.get("current_loop", 1)
    max_loops = state.get("max_loops", 2)

    # Build provenance entry
    timestamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    existing_run_history_for_num = ""
    try:
        if os.path.exists(report_path):
            with open(report_path, encoding="utf-8") as rf:
                raw_for_num = rf.read()
            from aido.doc_contract import has_markers, parse_regions

            if has_markers(report_path):
                rh_reg = next(
                    (r for r in parse_regions(raw_for_num) if r.name == "run_history"), None
                )
                if rh_reg is not None:
                    existing_run_history_for_num = "".join(
                        raw_for_num.splitlines(keepends=True)[
                            rh_reg.content_start_line - 1 : rh_reg.close_line - 1
                        ]
                    )
    except OSError:
        existing_run_history_for_num = ""
    run_num = _next_run_number(existing_run_history_for_num, fallback_loop=loop)
    clean_query = _clean_query_summary(query, max_len=100)

    # Determine config file name
    config_dict = state.get("research_config") or {}
    config_name = config_dict.get("_config_path", "defaults")

    # TASK-0: populate researcher detail only when run_stats contains actual values.
    # The T-10 researcher_node does not populate these keys; omit the sub-line rather
    # than emitting a row of "?" placeholders.
    if "claude_search_iterations" in stats:
        claude_detail = f"{stats['claude_search_iterations']} search iterations"
    else:
        claude_detail = "n/a (T-10 pipeline)"
    _model_keys = (
        "claude_brief_model",
        "claude_search_model",
        "claude_analysis_model",
        "claude_compile_model",
    )
    _has_model_stats = any(stats.get(k) is not None for k in _model_keys)
    if _has_model_stats:
        claude_models_line = (
            f"\n  - Brief: {stats.get('claude_brief_model', '?')} | "
            f"Search: {stats.get('claude_search_model', '?')} | "
            f"Analysis: {stats.get('claude_analysis_model', '?')} | "
            f"Compile: {stats.get('claude_compile_model', '?')}"
        )
    else:
        claude_models_line = ""

    gemini_detail = f"{stats.get('gemini_passes', '?')} external passes"
    gemini_model = stats.get("gemini_model", "skipped" if cfg.mode == MODE_SOLO else "?")

    # TASK-0: build usage summary from token_usage_log (authoritative for all backends).
    # The CC CLI tracker (get_active_tracker().totals["claude-code"]) is never populated
    # for direct API backend runs, producing near-zero counts in Run History.
    usage_lines = ""
    if token_log:
        log_in = sum(e.get("input_tokens", 0) for e in token_log)
        log_out = sum(e.get("output_tokens", 0) for e in token_log)
        log_calls = len(token_log)
        log_cost = sum(e.get("cost_usd", 0.0) for e in token_log)
        line = f"  - Claude: {log_in:,} in / {log_out:,} out ({log_calls} calls)"
        if log_cost:
            line += f" — ${log_cost:.4f}"
        usage_lines += f"\n{line}"
        usage_lines += f"\n  - **Total**: {log_in:,} in / {log_out:,} out ({log_calls} calls)"
    else:
        # Fallback: try CC CLI tracker for sessions that don't populate token_usage_log
        tracker = _backends.get_active_tracker()
        usage = tracker.totals if tracker else (state.get("usage_totals") or {})
        for backend_key in ("claude-code", "gemini-cli"):
            bt = usage.get(backend_key)
            if bt:
                label = "Claude" if "claude" in backend_key else "Gemini"
                line = (
                    f"  - {label}: {bt.get('input_tokens', 0):,} in / "
                    f"{bt.get('output_tokens', 0):,} out "
                    f"({bt.get('calls', 0)} calls, "
                    f"{bt.get('duration_ms', 0) / 1000:.1f}s)"
                )
                if bt.get("cost_usd"):
                    line += f" — ${bt['cost_usd']:.4f}"
                usage_lines += f"\n{line}"
        total_in = sum(
            usage.get(k, {}).get("input_tokens", 0) for k in ("claude-code", "gemini-cli")
        )
        total_out = sum(
            usage.get(k, {}).get("output_tokens", 0) for k in ("claude-code", "gemini-cli")
        )
        total_calls = sum(usage.get(k, {}).get("calls", 0) for k in ("claude-code", "gemini-cli"))
        if total_in or total_out:
            usage_lines += (
                f"\n  - **Total**: {total_in:,} in / {total_out:,} out ({total_calls} calls)"
            )

    from aido.__version__ import version_info

    # TASK-0: use round_number (T-10 outer rounds) when available; fall back to
    # current_loop (outer research graph iteration, always 1 for single runs).
    rounds_completed = state.get("round_number") or loop

    provenance = (
        f"\n\n### Run {run_num} — {timestamp}\n"
        f"- **aido**: {version_info()}\n"
        + (f"- **Registry ID**: {registry_id}\n" if registry_id else "")
        + f"- **Config**: `{config_name}`\n"
        f"- **Mode**: {cfg.mode}\n"
        f'- **Query**: "{clean_query}"\n'
        f"- **Loops**: {rounds_completed} (of {max_loops} max)\n"
        f"- **Claude researcher**: {claude_detail}{claude_models_line}\n"
        f"- **Gemini researcher**: {gemini_detail}\n"
        f"  - Model: {gemini_model}"
    )

    if usage_lines:
        provenance += f"\n- **Token usage**:{usage_lines}"

    # Add errors if any
    if stats.get("claude_error"):
        provenance += f"\n- **Claude error**: {stats['claude_error']}"
    if stats.get("gemini_error"):
        provenance += f"\n- **Gemini error**: {stats['gemini_error']}"

    # TASK-0 F-MS-7: embed verify_and_remediate findings + ambiguous items in
    # the Run History entry so the per-run record carries the integrity-fix audit
    # trail alongside the other run stats.
    verify_fix_log = state.get("verify_fix_log") or []
    verify_ambiguous = state.get("verify_ambiguous_items") or []
    verify_summary = state.get("verify_summary") or ""
    verify_model = state.get("verify_model") or ""
    verify_cost = state.get("verify_cost_usd")  # I-07: wire cost_usd from verify node
    if verify_fix_log or verify_ambiguous or verify_summary:
        cost_str = f", cost=${verify_cost:.4f}" if verify_cost else ""
        provenance += (
            f"\n- **verify_and_remediate**: "
            f"fix_count={len(verify_fix_log)}, "
            f"ambiguous_count={len(verify_ambiguous)}, "
            f"model={verify_model or 'n/a'}{cost_str}"
        )
        if verify_summary:
            provenance += f"\n  - Summary: {verify_summary}"
        for f in verify_fix_log[:20]:  # cap at 20 to keep Run History readable
            cls = f.get("class", "?")
            loc = f.get("location", "?")
            action = f.get("action", "?")
            provenance += f"\n  - [{cls}] {loc}: {action}"
        for a in verify_ambiguous[:20]:
            cls = a.get("class", "?")
            loc = a.get("location") or a.get("section") or "?"
            default = a.get("default_action", "?")
            concern = a.get("concern", "?")
            provenance += f"\n  - [AMBIGUOUS {cls}] {loc}: default={default}. {concern}"

    # TASK-0 T-8: persist the citation-enforcement loop outcome into Run History
    # so the self-heal audit trail survives in the doc itself (not only in logs).
    citation_downgrades = state.get("citation_downgrades") or []
    citation_attempts = state.get("citation_repair_attempts") or 0
    citation_complete = state.get("citation_enforcement_complete")
    if citation_downgrades or citation_attempts or citation_complete is not None:
        forced = [d for d in citation_downgrades if d.get("downgrade")]
        provenance += (
            f"\n- **citation_enforcement**: "
            f"repair_attempts={citation_attempts}, "
            f"downgrades={len(forced)}, "
            f"complete={bool(citation_complete)}"
        )
        for d in citation_downgrades[:20]:
            cls = d.get("classification", "?")
            url = d.get("url") or "(no url)"
            status = d.get("http_status", "?")
            action = "downgraded" if d.get("downgrade") else "kept+flagged"
            provenance += f"\n  - [{cls}] {url} (HTTP {status}): {action} → {d.get('tag', '')}"

    # Append provenance to the run_history region (markered docs only — Phase 4
    # cutover is in effect from Phase 1, so unmarked docs raise from write_region
    # above and we never reach here).
    try:
        with open(report_path, encoding="utf-8") as f:
            existing_content = f.read()
        from aido.doc_contract import has_markers, parse_regions

        if has_markers(report_path):
            # Read existing run_history content from the region; append provenance
            # to it (APPEND_ONLY enforcement requires the new content to start
            # with the existing content verbatim).
            regions = parse_regions(existing_content)
            run_history = next((r for r in regions if r.name == "run_history"), None)
            if run_history is None:
                log.error(
                    "commit_report_no_run_history_region",
                    report_path=report_path,
                    msg="research doc has markers but no run_history region — re-migrate via aido migrate-doc",
                )
                return Command(goto=_commit_goto(state), update={"reflect_output": reflect_output})
            existing_run_history = "".join(
                existing_content.splitlines(keepends=True)[
                    run_history.content_start_line - 1 : run_history.close_line - 1
                ]
            )
            existing_stripped = existing_run_history.rstrip("\n")
            new_run_history = existing_stripped + provenance + "\n"
            write_region(
                report_path,
                "run_history",
                new_run_history,
                mode="refine" if state.get("refine_mode") else "update",
                doc_kind="research",
            )

            # Also write ambiguous_items if the verifier produced any. The
            # ambiguous_items region accumulates across runs — read existing
            # content, then append a new block for this run.
            if verify_ambiguous:
                from aido.nodes.verify_and_remediate import render_ambiguous_block

                amb_region = next((r for r in regions if r.name == "ambiguous_items"), None)
                if amb_region is None:
                    log.warning(
                        "commit_report_no_ambiguous_items_region",
                        report_path=report_path,
                    )
                else:
                    existing_amb = "".join(
                        existing_content.splitlines(keepends=True)[
                            amb_region.content_start_line - 1 : amb_region.close_line - 1
                        ]
                    )
                    block = render_ambiguous_block(
                        verify_ambiguous,
                        run_number=run_num,
                        timestamp=timestamp,
                        mode="refine" if state.get("refine_mode") else "update",
                        model=verify_model or "n/a",
                    )
                    # Drop "(none yet ...)" placeholder if present.
                    cleaned = existing_amb
                    if "(none yet" in cleaned.lower():
                        cleaned = ""
                    combined = cleaned.rstrip("\n") + ("\n\n" if cleaned.strip() else "") + block
                    write_region(
                        report_path,
                        "ambiguous_items",
                        combined,
                        mode="refine" if state.get("refine_mode") else "update",
                        doc_kind="research",
                    )

            # TASK-0 T-09: render the validated provenance ledger into the
            # appendix_provenance region + persist the sidecar (+ mandatory link).
            _commit_provenance_appendix(report_path, state, regions)
    except OSError as e:
        log.error(
            "commit_report_provenance_failed",
            msg=f"  [commit_report] Failed to append provenance: {e}",
            error=str(e),
        )
        return Command(goto=_commit_goto(state), update={"reflect_output": reflect_output})

    # Fix markdown lint issues before committing
    from aido.cli_backends import fix_markdown_lint

    fix_markdown_lint(report_path)

    # Git add + commit
    # TASK-0: refuse to run git commands without an explicit project root.
    # Otherwise `cwd=root` falls through to the caller's cwd (e.g., pytest's
    # worktree) and lands commits on shared git state, corrupting the index
    # and leaving stray "docs(research): aido research — ..." commits in
    # history. Sibling to TASK-0 which fixed the same pattern in _run_cmd.
    root = os.environ.get("AIDO_PROJECT_ROOT")
    if not root:
        log.warning(
            "commit_report_skipped_no_root",
            msg=(
                "  [commit_report] Skipped git commit — AIDO_PROJECT_ROOT is not set "
                "(TASK-0 guard; would otherwise corrupt the caller's repo)"
            ),
        )
        return Command(goto=_commit_goto(state), update={"reflect_output": reflect_output})

    # Resolve the actual git root for the report file. When the report lives inside
    # a worktree (e.g. .worktrees/sw-3/), AIDO_PROJECT_ROOT points to the main
    # checkout where the worktree path is gitignored — git add stages nothing and
    # git commit silently fails. Use the worktree's own root instead.
    try:
        git_root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=os.path.dirname(report_path),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if git_root_result.returncode == 0:
            root = git_root_result.stdout.strip()
    except Exception:  # noqa: BLE001, S110 - use configured project root on git lookup failure
        pass  # fall back to AIDO_PROJECT_ROOT

    # TASK-0: classify the git outcome so a benign "nothing to commit" (idempotent
    # re-run / refine with no net change) is logged quietly while a REAL failure
    # (pre-commit-hook rejection, git error, failed `git add`) is surfaced loudly
    # (TASK-0 fail-loud) and recorded in commit_status. The doc is already on disk
    # at this point, so a failure never loses the artifact; whether a real failure
    # also aborts the run is governed by commit_report.fail_on_commit_error (default
    # False — log-loud-and-continue, since commit_report is the terminal node).
    commit_status = "failed"
    commit_failure_reason = ""
    try:
        # Use relative path for git
        rel_path = os.path.relpath(report_path, root)

        # Build commit message
        refine = state.get("refine_mode", False)
        action = "refine" if refine else "research"
        commit_msg = (
            f'docs(research): aido {action} — "{query[:50]}" (loop {run_num})\n\n'
            f"Config: {config_name} ({cfg.mode} mode)\n"
            f"Claude: {claude_detail} ({stats.get('claude_compile_model', '?')})\n"
            f"Gemini: {gemini_detail} ({gemini_model})"
        )

        add_result = subprocess.run(
            ["git", "add", rel_path],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if add_result.returncode != 0:
            # A failed `git add` is a real failure — without it, the later commit
            # would report a misleading "nothing to commit". Surface it directly.
            commit_failure_reason = (
                add_result.stderr.strip() or add_result.stdout.strip() or "(no output)"
            )[:200]
            log.error(
                "commit_report_commit_failed",
                msg=f"  [commit_report] git add failed (rc={add_result.returncode}): "
                f"{commit_failure_reason}",
                stage="add",
                returncode=add_result.returncode,
                stderr=add_result.stderr.strip()[:200],
                stdout=add_result.stdout.strip()[:200],
            )
        else:
            result = subprocess.run(
                ["git", "commit", "-m", commit_msg],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if result.returncode == 0:
                # Extract short hash
                hash_result = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                )
                short_hash = hash_result.stdout.strip() if hash_result.returncode == 0 else "?"
                commit_status = "committed"
                log.info(
                    "commit_report_committed",
                    msg=f"  [commit_report] Committed: {short_hash}",
                    short_hash=short_hash,
                )
            elif _is_benign_commit_skip(result.stdout, result.stderr):
                # Benign: nothing to commit (file unchanged since last commit, or an
                # idempotent re-run). Not a failure — log at INFO, don't alarm.
                commit_status = "nothing_to_commit"
                log.info(
                    "commit_report_nothing_to_commit",
                    msg="  [commit_report] Nothing to commit (doc unchanged) — skipping.",
                    returncode=result.returncode,
                    stdout=result.stdout.strip()[:200],
                )
            else:
                # Real failure (pre-commit-hook rejection, git error, etc.). The doc
                # is written but uncommitted — surface loudly (TASK-0 fail-loud).
                commit_failure_reason = (
                    result.stderr.strip() or result.stdout.strip() or "(no output)"
                )[:200]
                log.error(
                    "commit_report_commit_failed",
                    msg=f"  [commit_report] Git commit FAILED (rc={result.returncode}): "
                    f"{commit_failure_reason}",
                    stage="commit",
                    returncode=result.returncode,
                    stderr=result.stderr.strip()[:200],
                    stdout=result.stdout.strip()[:200],
                )
    except Exception as e:  # noqa: BLE001 - return a node-level commit failure
        # A git execution error (timeout, missing binary) is a real failure too.
        commit_failure_reason = str(e)[:200]
        log.error(
            "commit_report_commit_failed",
            msg=f"  [commit_report] Git error: {e}",
            stage="exception",
            error=str(e),
        )

    if commit_status == "failed":
        # Make the failure unmissable in the terminal run-summary, not just the logs.
        reflect_output += (
            f"\n⚠ Git commit FAILED — doc written but NOT committed: {commit_failure_reason}"
        )
        if cfg.commit_report.fail_on_commit_error:
            # B behavior (opt-in): abort with a non-zero exit so an autonomous chain
            # halts instead of leaving an uncommitted doc to be silently forgotten.
            raise SystemExit(
                "\n[commit_report] FATAL: git commit failed and "
                "commit_report.fail_on_commit_error is set.\n"
                f"  Reason: {commit_failure_reason}\n"
                f"  The research doc IS written to disk ({report_path}) — it is not\n"
                "  lost; only the commit failed. Recovery:\n"
                "    1. Inspect the failure above (commonly a pre-commit-hook rejection).\n"
                "    2. Fix the cause, then `git add` + `git commit` the doc manually.\n"
                "    3. To downgrade to log-and-continue, unset "
                "commit_report.fail_on_commit_error.\n"
            )

    return Command(
        goto=_commit_goto(state),
        update={"reflect_output": reflect_output, "commit_status": commit_status},
    )
