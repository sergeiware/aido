"""Review graph nodes."""

from __future__ import annotations

import subprocess
from typing import Literal

import structlog
from langgraph.graph import END
from langgraph.types import Command

import aido.cli_backends as _backends
import aido.research_config as _research_config
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn, make_family_caller
from aido.nodes.common import _cm, _get_graph_config
from aido.prompts import load_prompt
from aido.state import ReviewState

log = structlog.get_logger("aido.nodes.review")


def get_diff_node(state: ReviewState) -> dict:
    """Get the current git diff."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "diff", detail="reading git diff")
    try:
        result = subprocess.run(
            ["git", "diff", "--staged", "--diff-filter=ACMR"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        diff = result.stdout.strip()
        if not diff:
            result = subprocess.run(
                ["git", "diff", "--diff-filter=ACMR"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            diff = result.stdout.strip()
        return {"diff": diff or "(no changes found)"}
    except Exception as e:  # noqa: BLE001 - node returns a recoverable diff error
        return {"diff": f"[Error getting diff: {e}]"}


def craft_claude_review_prompt_node(
    state: ReviewState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Claude generates a refined review focus from the user query and diff summary."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "craft_focus", detail="Claude generating review focus")
    focus = state.get("focus", "")
    diff = state.get("diff", "")

    # Provide diff summary (first/last lines) for context without overwhelming
    diff_summary = diff[: _backends.CTX_TERTIARY] if diff else "(no diff)"

    if focus:
        prompt = (
            f"You are a senior code reviewer preparing a review strategy.\n"
            f"The user wants to review code changes with this focus: {focus}\n\n"
            f"Here is a sample of the diff:\n```diff\n{diff_summary}\n```\n\n"
            f"Generate the ideal review prompt that will catch the most important issues. "
            f"Consider: what specific patterns, anti-patterns, and concerns should the "
            f"reviewer look for given this diff and focus? What questions should they answer?\n"
            f"Output ONLY the refined review prompt, no preamble."
        )
    else:
        prompt = (
            f"You are a senior code reviewer preparing a review strategy.\n"
            f"Here is a sample of the diff to review:\n```diff\n{diff_summary}\n```\n\n"
            f"Generate the ideal review prompt for this code change. Consider the "
            f"languages, patterns, and scope of changes. What specific things should "
            f"a quality reviewer and architecture reviewer look for?\n"
            f"Output ONLY the refined review prompt, no preamble."
        )

    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)
    if not response.success:
        return {"quality_review": focus or "General code review"}

    return {"quality_review": response.content}


def craft_gemini_review_prompt_node(
    state: ReviewState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Gemini generates a refined review focus from the user query and diff summary."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "craft_focus", detail="Gemini generating review focus")
    focus = state.get("focus", "")
    diff = state.get("diff", "")

    diff_summary = diff[: _backends.CTX_TERTIARY] if diff else "(no diff)"

    if focus:
        prompt = (
            f"You are a senior code reviewer preparing a review strategy.\n"
            f"The user wants to review code changes with this focus: {focus}\n\n"
            f"Here is a sample of the diff:\n```diff\n{diff_summary}\n```\n\n"
            f"Generate the ideal review prompt that will catch the most important issues. "
            f"Consider: what specific patterns, anti-patterns, and concerns should the "
            f"reviewer look for given this diff and focus? What questions should they answer?\n"
            f"Output ONLY the refined review prompt, no preamble."
        )
    else:
        prompt = (
            f"You are a senior code reviewer preparing a review strategy.\n"
            f"Here is a sample of the diff to review:\n```diff\n{diff_summary}\n```\n\n"
            f"Generate the ideal review prompt for this code change. Consider the "
            f"languages, patterns, and scope of changes. What specific things should "
            f"a quality reviewer and architecture reviewer look for?\n"
            f"Output ONLY the refined review prompt, no preamble."
        )

    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="craft_focus_gemini",
    )
    if not response.success:
        return {"architecture_review": focus or "General code review"}

    return {"architecture_review": response.content}


def merge_review_prompts_node(
    state: ReviewState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Synthesize Claude and Gemini's review focus prompts into one."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "merge_review_prompts", detail="merging review strategies")
    claude_focus = state.get("quality_review", "")
    gemini_focus = state.get("architecture_review", "")

    prompt = load_prompt(
        "merge_review_prompts", claude_focus=claude_focus, gemini_focus=gemini_focus
    )

    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)
    crafted = response.content if response.success else (claude_focus or gemini_focus)

    log.info("cli", msg=f"[merge_review_prompts] Crafted review focus ({len(crafted)} chars)")

    return {
        "merged_review_prompt": crafted,
        "quality_review": "",
        "architecture_review": "",
    }


def quality_review_node(state: ReviewState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Quality review via Claude Code (conventions, security, common mistakes)."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "quality", detail="Claude reviewing code quality")
    diff = state.get("diff", "")
    # Use crafted focus (from focus crafting phase) or refined focus (from blind-spot loop)
    focus = state.get("merged_review_prompt", "") or state.get("focus", "")

    history_context = ""
    history = state.get("review_history", "")
    if history:
        history_context = (
            f"\n\n## Previous Review Findings (build on these, don't repeat them)\n"
            f"{history[: _backends.CTX_HISTORY]}\n"
        )

    focus_line = f"\nFocus area: {focus}" if focus else ""
    prompt = load_prompt(
        "quality_review",
        focus_line=focus_line,
        history_context=history_context,
        diff=diff[: _backends.CTX_PRIMARY],
    )
    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)

    if not response.success:
        return {"quality_review": f"[Quality review error: {response.error}]"}

    return {"quality_review": response.content}


def architecture_review_node(state: ReviewState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Architecture review via Gemini CLI (design decisions, patterns)."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "architecture", detail="Gemini reviewing architecture")
    diff = state.get("diff", "")
    focus = state.get("merged_review_prompt", "") or state.get("focus", "")

    history_context = ""
    history = state.get("review_history", "")
    if history:
        history_context = (
            f"\n\n## Previous Review Findings (build on these, don't repeat them)\n"
            f"{history[: _backends.CTX_HISTORY]}\n"
        )

    focus_line = f"\nFocus area: {focus}" if focus else ""
    prompt = load_prompt(
        "architecture_review",
        focus_line=focus_line,
        history_context=history_context,
        diff=diff[: _backends.CTX_PRIMARY],
    )
    cfg = _get_graph_config(state)
    response = _research_config.invoke_with_fallback(
        cfg.gemini_models,
        make_family_caller(invoke, Family.GEMINI),
        prompt,
        timeout_s=cfg.gemini_timeout_s,
        node_name="architecture_review",
    )

    if not response.success:
        return {"architecture_review": f"[Architecture review error: {response.error}]"}

    return {"architecture_review": response.content}


def merge_review_node(
    state: ReviewState, *, invoke: AuthorizedInvoke | None = None
) -> Command[Literal["review_refinement", "post_review_to_jira", "__end__"]]:
    """Merge parallel review findings into a unified report, accumulate history.

    Routes to review_refinement (more loops), post_review_to_jira (done + Jira), or END.
    """
    p = _backends.get_active_progress()
    if p:
        loop = state.get("current_loop", 1)
        p.progress("review", "merge", detail=f"merging findings loop {loop}")
    quality = state.get("quality_review", "")
    architecture = state.get("architecture_review", "")
    loop = state.get("current_loop", 1)
    max_loops = state.get("max_loops", 1)

    history_context = ""
    history = state.get("review_history", "")
    if history:
        history_context = (
            f"\n\n## Accumulated Findings from Previous Loops\n{history[: _backends.CTX_HISTORY]}\n\n"
            f"Integrate new findings with existing ones. Remove duplicates. "
            f"Upgrade severity if new evidence supports it.\n"
        )

    prompt = load_prompt(
        "merge_review",
        history_context=history_context,
        loop=loop,
        max_loops=max_loops,
        quality=quality,
        architecture=architecture,
    )
    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)

    if not response.success:
        return Command(goto=END, update={"merged_report": f"[Merge error: {response.error}]"})

    merged = response.content

    # Accumulate history for next loop (trimmed to prevent unbounded growth)
    new_history = (
        history + f"\n\n--- Loop {loop} ---\n{merged}"
        if history
        else f"--- Loop {loop} ---\n{merged}"
    )
    new_history = _backends.trim_history(new_history)

    log.info("cli", msg=f"[merge_review] Loop {loop}/{max_loops} complete")

    updates = {
        "merged_report": merged,
        "review_history": new_history,
        "current_loop": loop + 1,
    }

    # Route: more loops remaining → refinement, done → Jira or END
    next_loop = loop + 1
    if next_loop <= max_loops:
        goto = "review_refinement"
    elif state.get("jira_key"):
        goto = "post_review_to_jira"
    else:
        goto = END

    return Command(goto=goto, update=updates)


def review_refinement_node(state: ReviewState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Analyze review findings for blind spots and generate refined focus for next loop."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "refinement", detail="identifying blind spots")
    merged = state.get("merged_report", "")
    diff = state.get("diff", "")
    loop = state.get("current_loop", 2)  # Already incremented by merge
    max_loops = state.get("max_loops", 1)

    prompt = load_prompt(
        "review_refinement",
        merged=merged[: _backends.CTX_SECONDARY],
        diff=diff[: _backends.CTX_HISTORY],
        loop=loop,
        max_loops=max_loops,
    )

    response = call_turn(invoke, prompt, family=Family.CLAUDE, model=_cm(state), max_turns=1)
    refined = response.content if response.success else ""

    if refined:
        log.info(
            "cli",
            msg=f"[review_refinement] Blind spots identified, refining focus ({len(refined)} chars)",
        )
    else:
        log.info("cli", msg="[review_refinement] No refinement generated")

    return {"merged_review_prompt": refined}


def post_review_to_jira_node(state: ReviewState, *, invoke: AuthorizedInvoke | None = None) -> dict:
    """Post the merged review report as a Jira comment."""
    p = _backends.get_active_progress()
    if p:
        p.progress("review", "jira_comment", detail="posting review to Jira")
    jira_key = state.get("jira_key", "")
    merged_report = state.get("merged_report", "")

    if not jira_key or not merged_report:
        return {}

    content = f"## Code Review Results\n\n{merged_report}"
    prompt = (
        f"Use mcp__mcp-atlassian__jira_add_comment to add a comment to {jira_key} "
        f"with the following content:\n\n{content}"
    )
    response = call_turn(
        invoke,
        prompt,
        family=Family.CLAUDE,
        model="sonnet",
        max_turns=3,
        allowed_tools=["mcp__mcp-atlassian__jira_add_comment"],
    )
    if not response.success:
        log.info("cli", msg=f"[Warning] Failed to post review to {jira_key}: {response.error}")

    return {}
