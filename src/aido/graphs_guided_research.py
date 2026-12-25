"""Guided research graph — seed-phase + LLM draft generation + review loop.

Phase 2H (aido-draft-graph.md §D7):
  START → seed_node → generate_draft_node → review_draft_node
        → [revise: review_draft_node] → finalize_draft_node → END

Usage: aido draft research "seed topic"

The auto-research edge from Phase 2C is removed per D7.
After finalization, user runs: aido research --stub <path>
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NotRequired

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import call_turn

log = structlog.get_logger("aido.graphs.guided_research")


_DEFAULT_DRAFT_MODEL = "sonnet"

_SMOKE_DRAFT_CONTENT = (
    "[SMOKE MODE] This is a canned LLM-generated draft prompt.\n\n"
    "**Role identity:** Smoke-test researcher\n\n"
    "**Research questions:**\n1. Smoke question 1\n2. Smoke question 2\n\n"
    "<grounding_instructions>\nSmoke grounding anchor.\n</grounding_instructions>\n\n"
    "**Output path:** docs/research/smoke-research.md\n"
    "**Model recommendation:** flash"
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class GuidedResearchState(TypedDict):
    """State for the Phase 2H guided research graph (seed → draft → review → finalize)."""

    template_text: str
    registry_id: str
    seed: str  # positional CLI arg — short topic description
    output_path: str  # target doc path (auto-derived from seed if blank)
    stub_path: str  # actual path where stub was created
    draft_text: str  # current prompt_draft section content
    draft_round: int  # round number (0=seed, 1=LLM draft, N=revision)
    draft_model: str  # model for draft generation ("sonnet", "opus", etc.)
    draft_confirmed: bool  # True once user confirms draft in review loop
    pending_feedback: str  # carry feedback from review_draft to next invocation
    smoke_mode: bool
    prompt_file: NotRequired[str]
    verbatim_prompt: NotRequired[str]

    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# Helpers (module-level so tests can patch them)
# ---------------------------------------------------------------------------


def _read_template() -> str:
    """Read the canonical prompt template through the shared fail-loud resolver."""
    from aido.graphs_prompt_draft import _read_template as _pt_read_template

    return _pt_read_template()


def _commit_stub(path: Path, message: str) -> bool:
    """Commit stub file to git at AIDO_PROJECT_ROOT. Fails open."""
    root = os.environ.get("AIDO_PROJECT_ROOT", "")
    if not root:
        log.debug("commit_stub_skipped", reason="AIDO_PROJECT_ROOT not set")
        return False
    try:
        rel = os.path.relpath(str(path), root)
        subprocess.run(["git", "add", rel], cwd=root, capture_output=True, timeout=10, check=False)
        result = subprocess.run(
            ["git", "commit", "-m", message],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        success = result.returncode == 0
        if success:
            log.debug("commit_stub_ok", path=str(path))
        else:
            log.debug("commit_stub_failed", stderr=result.stderr.strip())
        return success
    except Exception as exc:  # noqa: BLE001 - draft commits are best-effort
        log.debug("commit_stub_error", exc=str(exc))
        return False


def _seed_to_slug(seed: str) -> str:
    """Convert a seed topic to a filesystem-safe slug for the output path."""
    import re

    slug = seed.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[\s-]+", "-", slug).strip("-")
    return slug[:60] or "research"


def _build_generation_prompt(seed: str, template_text: str) -> str:
    """Build the Sonnet prompt that generates a full research prompt from a seed."""
    return (
        "You are generating a complete research prompt for the aido research system.\n\n"
        f"## Seed topic\n{seed}\n\n"
        f"## Research prompt template\n{template_text}\n\n"
        "## Task\n"
        "Generate a complete, well-structured research prompt following the template.\n"
        "Include ALL of the following:\n"
        "1. A domain-specific **Role identity** narrative tailored to the seed topic\n"
        "2. A **## Background** section if the seed implies prior context (otherwise omit)\n"
        "3. **Research questions** — 3-6 specific, answerable questions\n"
        "4. The full `<grounding_instructions>` block from the template, with the role "
        "identity substituted into the [ROLE IDENTITY] placeholder and the temporal scope "
        "set as the opening clause of `<grounding_instructions>` (do not add a separate "
        "`## Temporal Scope` section)\n"
        "5. At the end, on separate lines:\n"
        "   **Output path:** docs/research/<slug>.md\n"
        "   **Model recommendation:** <tier from template cheat sheet>\n\n"
        "Output ONLY the prompt text. No preamble, no explanation, no markdown fences."
    )


def _build_revision_prompt(seed: str, current_draft: str, feedback: str, template_text: str) -> str:
    """Build the Sonnet prompt that revises a draft based on user feedback."""
    return (
        "You are revising a research prompt for the aido research system.\n\n"
        f"## Original seed topic\n{seed}\n\n"
        f"## Current draft prompt\n{current_draft}\n\n"
        f"## User feedback\n{feedback}\n\n"
        f"## Research prompt template (for reference)\n{template_text}\n\n"
        "## Task\n"
        "Revise the draft prompt to address the user's feedback. "
        "Keep the full template structure (role identity, research questions, "
        "grounding_instructions with temporal scope as its opening clause, output path, "
        "model recommendation; do not add a separate `## Temporal Scope` section).\n\n"
        "Output ONLY the revised prompt text. No preamble, no explanation."
    )


def _model_to_gemini_id(model_tier: str) -> str:
    """Map aido model tier to Gemini model ID for research calls."""
    from aido.gemini.client import _NAMED_ALIASES

    pro_id = _NAMED_ALIASES["pro"][0]
    flash_id = _NAMED_ALIASES["flash"][0]
    _map = {
        "pro": pro_id,
        "flash": flash_id,
        "deep-think": pro_id,
        "deep-research": pro_id,
        "opus": pro_id,
    }
    return _map.get(model_tier, pro_id)


# ---------------------------------------------------------------------------
# Phase 2H nodes
# ---------------------------------------------------------------------------


def seed_node(state: GuidedResearchState) -> dict:
    """Phase 1: Create DB row + stub file with prompt_draft section at round=0.

    Derives output_path from seed if not provided.  Commits stub to git.
    """
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="guided", node="seed", smoke=smoke)

    seed = (state.get("seed") or "").strip()
    prompt_file = (state.get("prompt_file") or "").strip()
    verbatim_prompt = state.get("verbatim_prompt") or ""
    if prompt_file and not verbatim_prompt:
        verbatim_prompt = Path(prompt_file).read_text(encoding="utf-8")
    registry_id = state.get("registry_id", "")
    template_text = state.get("template_text") or _read_template()
    draft_model = state.get("draft_model") or _DEFAULT_DRAFT_MODEL

    output_path = (state.get("output_path") or "").strip()
    if not output_path:
        slug_source = seed or (Path(prompt_file).stem if prompt_file else "")
        slug = _seed_to_slug(slug_source) if slug_source else "research"
        root = os.environ.get("AIDO_PROJECT_ROOT", "")
        if root:
            output_path = str(Path(root) / "docs" / "research" / f"{slug}.md")
        else:
            output_path = f"docs/research/{slug}.md"

    date_str = datetime.now(UTC).strftime("%Y-%m-%d")

    from aido.doc_contract import create_research_draft_stub

    path = Path(output_path)

    if smoke:
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="aido-smoke-")) / "smoke-draft.md"
        path = tmp
        output_path = str(tmp)

    path.parent.mkdir(parents=True, exist_ok=True)
    draft_seed = (
        verbatim_prompt.removesuffix("\n") if verbatim_prompt else (seed or "(no seed provided)")
    )
    create_research_draft_stub(
        path,
        seed=draft_seed,
        registry_id=registry_id,
        model=draft_model,
        date_str=date_str,
    )

    if not smoke:
        commit_label = seed[:50] if seed else (Path(prompt_file).name if prompt_file else "")
        _commit_stub(
            path,
            f"docs(draft): seed stub {registry_id} — {commit_label}",
        )

    log.info("cli", msg=f"  [draft] Stub created: {path}")
    log.info("cli", msg=f"  [draft] Registry ID:  {registry_id}")
    log.debug("node_exit", graph="guided", node="seed", stub_path=str(path))

    return {
        "template_text": template_text,
        "output_path": output_path,
        "stub_path": str(path),
        "draft_text": verbatim_prompt or seed,
        "draft_round": 0,
        "draft_model": draft_model,
        "draft_confirmed": False,
        "pending_feedback": "",
        "verbatim_prompt": verbatim_prompt,
    }


def generate_draft_node(state: GuidedResearchState) -> dict:
    """Phase 2: Call Claude Sonnet to expand the seed into a full structured prompt.

    Writes the LLM-generated draft into the stub's prompt_draft section (round=1)
    and commits the stub. When ``verbatim_prompt`` is provided, preserves the
    hand-authored prompt unchanged without invoking an LLM.
    """
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="guided", node="generate_draft", smoke=smoke)

    verbatim_prompt = state.get("verbatim_prompt") or ""
    if verbatim_prompt:
        log.info("cli", msg="  [draft] LLM draft: skipped (verbatim prompt file)")
        log.debug("node_exit", graph="guided", node="generate_draft", verbatim=True)
        return {"draft_text": verbatim_prompt, "draft_round": 0}

    stub_path = state.get("stub_path", "")
    registry_id = state.get("registry_id", "")
    path = Path(stub_path)

    from aido.doc_contract import update_frontmatter_field, write_region

    def _next_round(current: int) -> int:
        return current + 1

    # AIDO_MOCK_DRAFT=1 skips the API call for the D6 interrupt-protocol integration tests
    # without setting smoke_mode (which would also suppress the review_draft interrupt).
    mock_draft = smoke or os.environ.get("AIDO_MOCK_DRAFT") == "1"
    if mock_draft:
        draft = _SMOKE_DRAFT_CONTENT
        write_region(path, "prompt_draft", draft, doc_kind="research")
        update_frontmatter_field(path, "refine_round", "1")
        log.info("cli", msg="  [draft] LLM draft: skipped (mock)")
        log.debug("node_exit", graph="guided", node="generate_draft", smoke=smoke)
        return {"draft_text": draft, "draft_round": 1}

    seed = state.get("seed", "")
    template_text = state.get("template_text", "")
    draft_model = state.get("draft_model", _DEFAULT_DRAFT_MODEL)

    gen_prompt = _build_generation_prompt(seed, template_text)

    from aido.research.backends import BackendConfig, make_backend

    backend = make_backend(BackendConfig())
    log.info("cli", msg=f"  [draft] Generating prompt draft — model: {draft_model}")
    response = backend.create(
        model=draft_model,
        messages=[{"role": "user", "content": gen_prompt}],
        system="",
        max_tokens=8192,
    )
    draft = "".join(b.text for b in response.content if b.type == "text").strip() or seed

    new_round = _next_round(state.get("draft_round", 0))
    write_region(path, "prompt_draft", draft, doc_kind="research")
    update_frontmatter_field(path, "refine_round", str(new_round))
    _commit_stub(path, f"docs(draft): LLM draft {registry_id} (round {new_round})")

    log.info("cli", msg=f"  [draft] Draft generated ({len(draft)} chars)")
    log.debug("node_exit", graph="guided", node="generate_draft", draft_round=new_round)

    return {"draft_text": draft, "draft_round": new_round}


def review_draft_node(state: GuidedResearchState) -> dict:
    """Phase 3: Present draft to user via AIDO_INTERRUPT; loop on feedback.

    If state.pending_feedback is set (carried from previous review cycle),
    regenerates the draft with Sonnet before presenting to the user again.
    Returns draft_confirmed=True to proceed, or draft_confirmed=False + pending_feedback
    to route back for another revision cycle.
    """
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="guided", node="review_draft", smoke=smoke)

    if smoke:
        log.debug("node_exit", graph="guided", node="review_draft", confirmed=True, smoke=True)
        return {"draft_confirmed": True, "pending_feedback": ""}

    verbatim_prompt = state.get("verbatim_prompt") or ""
    if verbatim_prompt:
        log.debug("node_exit", graph="guided", node="review_draft", confirmed=True, verbatim=True)
        return {
            "draft_confirmed": True,
            "draft_text": verbatim_prompt,
            "draft_round": 0,
            "pending_feedback": "",
        }

    stub_path = state.get("stub_path", "")
    registry_id = state.get("registry_id", "")
    draft_text = state.get("draft_text", "")
    draft_round = state.get("draft_round", 1)
    pending_feedback = (state.get("pending_feedback") or "").strip()
    path = Path(stub_path)

    from aido.doc_contract import update_frontmatter_field, write_region

    # If carrying feedback from previous cycle — regenerate first
    if pending_feedback:
        seed = state.get("seed", "")
        template_text = state.get("template_text", "")
        draft_model = state.get("draft_model", _DEFAULT_DRAFT_MODEL)

        from aido.research.backends import BackendConfig, make_backend

        backend = make_backend(BackendConfig())
        log.info(
            "cli", msg=f"  [draft] Revising draft (round {draft_round + 1}) — model: {draft_model}"
        )
        rev_prompt = _build_revision_prompt(seed, draft_text, pending_feedback, template_text)
        response = backend.create(
            model=draft_model,
            messages=[{"role": "user", "content": rev_prompt}],
            system="",
            max_tokens=8192,
        )
        revised = "".join(b.text for b in response.content if b.type == "text").strip()
        if revised:
            draft_text = revised

        draft_round += 1
        new_round = draft_round
        write_region(path, "prompt_draft", draft_text, doc_kind="research")
        update_frontmatter_field(path, "refine_round", str(new_round))
        _commit_stub(path, f"docs(draft): revision round {new_round} for {registry_id}")
        log.info("cli", msg=f"  [draft] Revision complete (round {new_round})")

    from langgraph.types import interrupt as _interrupt

    decision = _interrupt(
        {
            "type": "review_draft",
            "message": (
                f"Draft prompt (round {draft_round}):\n\n{draft_text}\n\n"
                "Leave feedback blank to confirm, or describe changes to revise."
            ),
            "draft_text": draft_text,
            "draft_round": draft_round,
            "registry_id": registry_id,
            "fields": {
                "feedback": {
                    "label": "Feedback (blank = confirm)",
                    "hint": "Describe what to change, or leave blank to confirm the draft",
                    "current": "",
                }
            },
        }
    )

    if not isinstance(decision, dict):
        decision = {}

    feedback = (decision.get("feedback") or "").strip()

    log.debug(
        "node_exit",
        graph="guided",
        node="review_draft",
        confirmed=(not feedback),
        draft_round=draft_round,
    )

    if not feedback:
        return {
            "draft_confirmed": True,
            "draft_text": draft_text,
            "draft_round": draft_round,
            "pending_feedback": "",
        }
    return {
        "draft_confirmed": False,
        "draft_text": draft_text,
        "draft_round": draft_round,
        "pending_feedback": feedback,
    }


def finalize_draft_node(state: GuidedResearchState) -> dict:
    """Phase 4: Promote prompt_draft → appendix_research_prompt (IMMUTABLE), update DB, print next steps.

    Per TASK-0 N-CV-1, this is the only REPLACEABLE → IMMUTABLE transition that
    happens at write time. The appendix_research_prompt region's
    ModeDependentKind(default=IMMUTABLE, modes={'draft': REPLACEABLE}) allows the
    write under mode='draft'; switch_region_kind then flips the marker so all
    subsequent default-mode writes (e.g. from `aido research --stub <path>`) raise
    KindViolation.
    """
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="guided", node="finalize_draft", smoke=smoke)

    stub_path = state.get("stub_path", "")
    registry_id = state.get("registry_id", "")
    draft_model = state.get("draft_model", _DEFAULT_DRAFT_MODEL)
    path = Path(stub_path)
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")

    # TASK-0 N-CV-1 mapping: read prompt_draft content, format it as the final
    # appendix, write to appendix_research_prompt with mode="draft" (REPLACEABLE under
    # that mode per the research registry's ModeDependentKind), then flip the marker
    # kind to IMMUTABLE so subsequent default-mode writes raise KindViolation.
    from aido.doc_contract import (
        RegionKind,
        parse_regions,
        switch_region_kind,
        update_frontmatter_field,
        write_region,
    )

    raw = path.read_text(encoding="utf-8")
    regions = parse_regions(raw)
    draft_region = next((r for r in regions if r.name == "prompt_draft"), None)
    if draft_region is None:
        raise RuntimeError(
            f"finalize_draft_node: prompt_draft region not found in {path} — "
            "stub was not created via create_research_draft_stub()"
        )
    verbatim_prompt = state.get("verbatim_prompt") or ""
    if verbatim_prompt:
        draft_content = verbatim_prompt
    else:
        lines = raw.splitlines(keepends=True)
        draft_content = "".join(
            lines[draft_region.content_start_line - 1 : draft_region.close_line - 1]
        ).strip()

    final_prompt = (
        f"## Appendix: Research Prompt\n\n"
        f"**Registry ID:** {registry_id}\n"
        f"**Model:** {draft_model}\n"
        f"**Date:** {date_str}\n\n"
        f"---\n\n"
        f"{draft_content}\n\n"
        f"> **Feedback:**\n>\n> - <enter feedback here>\n"
    )
    write_region(
        path,
        "appendix_research_prompt",
        final_prompt,
        mode="draft",
        doc_kind="research",
    )
    # Flip the marker so subsequent default-mode writes hit IMMUTABLE
    switch_region_kind(path, "appendix_research_prompt", RegionKind.IMMUTABLE)
    update_frontmatter_field(path, "status", "complete")

    if not smoke:
        from aido.graphs_prompt_draft import _finalize_prompt_row

        project = os.environ.get("AIDO_PROJECT", "aido")
        _finalize_prompt_row(
            registry_id=registry_id,
            project=project,
            doc_path=str(path),
            model=draft_model,
            prompt_text=draft_content,
            query=state.get("seed") or "",
        )
        _commit_stub(path, f"docs(draft): finalize prompt {registry_id}")

    log.info("cli", msg=f"\n  [draft] Draft finalized: {path}")
    log.info("cli", msg=f"  [draft] Registry ID:    {registry_id}")
    log.info("cli", msg="\nNext steps:")
    log.info("cli", msg=f"  aido research --stub {path}")
    log.debug("node_exit", graph="guided", node="finalize_draft", stub_path=str(path))

    return {"stub_path": str(path), "draft_text": final_prompt}


# ---------------------------------------------------------------------------
# Standalone research phase node (kept for aido research --stub)
# ---------------------------------------------------------------------------


_SMOKE_RESEARCH_CONTENT = (
    "[SMOKE MODE] This is a canned research result — no real Gemini call was made.\n\n"
    "[VERIFIABLE] Smoke mode exercises the full graph without consuming API tokens.\n\n"
    "To run real research, omit the --smoke flag."
)

_SMOKE_SOURCES_CONTENT = (
    "Sources are cited inline in the findings section above.\n"
    "Review the findings for [VERIFIABLE] / [HEURISTIC] tags."
)


def run_research_phase_node(
    state: GuidedResearchState, *, invoke: AuthorizedInvoke | None = None
) -> dict:
    """Run Gemini research using the confirmed prompt; write results to stub sections.

    Used by standalone 'aido research --stub <path>' — not called from the
    guided_research_graph (D7: no auto-research edge).
    """
    smoke = state.get("smoke_mode", False)
    stub_path = state.get("stub_path", "")
    model_tier = state.get("model_tier", "pro")

    log.debug(
        "node_entry",
        graph="guided",
        node="run_research",
        stub=stub_path,
        model=model_tier,
        smoke=smoke,
    )

    if not stub_path:
        raise ValueError("stub_path not set — draft phase must complete before research")

    # TASK-0: post-migration, findings + sources are sub-sections of the `body`
    # region (which holds the full ## Findings / ## Sources / ## Temporal Scope
    # markdown). The legacy writer wrote to two separate sections; the new
    # writer puts both into one body region.
    from aido.doc_contract import write_region

    path = Path(stub_path)

    if smoke:
        body = (
            f"## Findings\n\n{_SMOKE_RESEARCH_CONTENT}\n\n## Sources\n\n{_SMOKE_SOURCES_CONTENT}\n"
        )
        write_region(path, "body", body, doc_kind="research")
        log.info("cli", msg=f"  [guided_research] Smoke complete — stub: {stub_path}")
        log.debug("node_exit", graph="guided", node="run_research", smoke=True)
        return {
            "research_result": _SMOKE_RESEARCH_CONTENT,
            "research_complete": True,
        }

    prompt_text = state.get("prompt_text", "")
    gemini_model = _model_to_gemini_id(model_tier)
    log.info("cli", msg=f"  [guided_research] Starting research — model: {gemini_model}")
    log.info("cli", msg=f"  [guided_research] Stub: {stub_path}")

    response = call_turn(invoke, prompt_text, family=Family.GEMINI, model=gemini_model)

    research_result = ""
    research_complete = False

    if response.success and response.content:
        research_result = response.content
        sources_note = (
            "Sources are cited inline in the findings section above.\n"
            "Review the findings for [VERIFIABLE] / [HEURISTIC] tags."
        )
        body = f"## Findings\n\n{research_result}\n\n## Sources\n\n{sources_note}\n"
        write_region(path, "body", body, doc_kind="research")
        research_complete = True
        log.info(
            "cli",
            msg=f"  [guided_research] Research complete — {len(research_result)} chars written",
        )
    else:
        error = response.error or "unknown error"
        log.info("cli", msg=f"  [guided_research] Research failed: {error}")
        write_region(
            path,
            "body",
            (f"## Findings\n\n[Research failed: {error}]\n\nRetry: aido research --stub {path}\n"),
            doc_kind="research",
        )

    new_status = "complete" if research_complete else "error"
    log.debug("node_exit", graph="guided", node="run_research", status=new_status)

    return {
        "research_result": research_result,
        "research_complete": research_complete,
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def _route_after_review(state: GuidedResearchState) -> str:
    """After review_draft: finalize if confirmed, loop back if not."""
    if state.get("draft_confirmed"):
        return "finalize_draft"
    return "review_draft"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_guided_research_graph():
    """Build the guided_research_graph for 'aido draft research'.

    Phase 2H flow (D7):
        START → seed_node → generate_draft_node → review_draft_node
              → [revise: review_draft_node] → finalize_draft_node → END

    The auto-research edge (Phase 2C) is removed per D7.
    After finalization, user runs: aido research --stub <path>
    """
    from aido.graphs import _get_checkpointer

    graph = StateGraph(GuidedResearchState)

    graph.add_node("seed", seed_node)
    graph.add_node("generate_draft", generate_draft_node)
    graph.add_node("review_draft", review_draft_node)
    graph.add_node("finalize_draft", finalize_draft_node)

    graph.add_edge(START, "seed")
    graph.add_edge("seed", "generate_draft")
    graph.add_edge("generate_draft", "review_draft")
    graph.add_conditional_edges(
        "review_draft",
        _route_after_review,
        {"finalize_draft": "finalize_draft", "review_draft": "review_draft"},
    )
    graph.add_edge("finalize_draft", END)

    return graph.compile(checkpointer=_get_checkpointer())
