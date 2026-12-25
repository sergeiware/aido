"""Prompt draft graph — interactive research prompt drafting with stub creation.

Phase 2B (aido-draft-graph.md):
  START → load_template → draft_prompt → confirm_prompt
       → [revise: draft_prompt] → validate_model → create_stub → END

Usage: aido draft
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import structlog
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from aido.canonical_resources import default_package_fallback, resolve_canonical

log = structlog.get_logger("aido.graphs.prompt_draft")


_TEMPLATE_RELPATH = "research/prompts/TEMPLATE.md"
_DEFAULT_MODEL = "pro"
_HIGH_GATE_MODELS = frozenset({"deep-think", "deep-research", "opus"})


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class PromptDraftState(TypedDict):
    """State for the prompt drafting graph."""

    template_text: str  # Contents of TEMPLATE.md
    registry_id: str  # Assigned R-N ID (e.g., "R-42")
    role_identity: str  # Role identity narrative from user
    research_questions: str  # Research questions from user
    model_tier: str  # Selected model tier ("pro", "deep-think", etc.)
    output_path: str  # Target doc path for stub
    prompt_text: str  # Assembled full prompt (set by confirm_prompt_node)
    confirmed: bool  # User confirmed prompt is final
    stub_path: str  # Actual path where stub was created
    smoke_mode: bool  # True when running in smoke/test mode (no real API calls)
    messages: Annotated[list, add_messages]


# ---------------------------------------------------------------------------
# Helpers (module-level so tests can patch them)
# ---------------------------------------------------------------------------


def _read_template() -> str:
    """Read the resolver-selected canonical research-prompt template."""
    project_root = os.environ.get("AIDO_PROJECT_ROOT", "")
    start = Path(project_root) if project_root else Path.cwd()
    return resolve_canonical(
        _TEMPLATE_RELPATH,
        start=start,
        mode="working-tree",
        allow_package_fallback=default_package_fallback(start),
    ).read_text(encoding="utf-8")


def _get_next_registry_id(project: str) -> str:
    """Get next R-N registry ID from aido postgres DB. Falls back to timestamp-based ID."""
    import re

    try:
        from sqlalchemy import text as sa_text

        from aido.db_engine import get_engine

        with get_engine().connect() as conn:
            rows = conn.execute(
                sa_text(
                    "SELECT registry_id FROM research_prompts "
                    "WHERE project = :project ORDER BY created_at DESC"
                ),
                {"project": project},
            ).fetchall()
        max_n = 0
        for (rid,) in rows:
            m = re.match(r"R-(\d+)$", rid or "")
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"R-{max_n + 1}"
    except Exception:  # noqa: BLE001 — registry ID generation failure falls back to timestamp-based ID
        ts = int(datetime.now(UTC).timestamp())
        return f"R-{ts}"


def _create_draft_row(
    registry_id: str, project: str, query: str, *, prompt_text: str | None = None
) -> bool:
    """Create research_prompts draft row at session start. Returns True on success."""
    try:
        from sqlalchemy import text as sa_text

        from aido.db_engine import get_engine

        row_id = f"{project}-{registry_id}"
        with get_engine().begin() as conn:
            dialect = conn.dialect.name
            p = {
                "id": row_id,
                "registry_id": registry_id,
                "project": project,
                "doc_path": None,
                "model": None,
                "prompt_text": prompt_text,
                "run_date": None,
                "config": "{}",
                "created_at": datetime.now(UTC).isoformat(),
                "status": "draft",
                "query": query or None,
            }
            if dialect == "sqlite":
                conn.execute(
                    sa_text(
                        "INSERT OR IGNORE INTO research_prompts "
                        "(id, registry_id, project, doc_path, model, prompt_text, "
                        "run_date, config, created_at, status, query) "
                        "VALUES (:id, :registry_id, :project, :doc_path, :model, :prompt_text, "
                        ":run_date, :config, :created_at, :status, :query)"
                    ),
                    p,
                )
            else:
                conn.execute(
                    sa_text(
                        "INSERT INTO research_prompts "
                        "(id, registry_id, project, doc_path, model, prompt_text, "
                        "run_date, config, created_at, status, query) "
                        "VALUES (:id, :registry_id, :project, :doc_path, :model, :prompt_text, "
                        ":run_date, :config, :created_at, :status, :query) "
                        "ON CONFLICT (id) DO NOTHING"
                    ),
                    p,
                )
        return True
    except Exception:  # noqa: BLE001 — draft row creation failure returns False; prompt drafting continues without DB tracking
        return False


def _finalize_prompt_row(
    *,
    registry_id: str,
    project: str,
    doc_path: str,
    model: str,
    prompt_text: str,
    query: str,
) -> bool:
    """Finalize research_prompts row with full content on stub creation. Returns True on success."""
    try:
        from sqlalchemy import text as sa_text

        from aido.db_engine import get_engine

        row_id = f"{project}-{registry_id}"
        with get_engine().begin() as conn:
            conn.execute(
                sa_text(
                    "UPDATE research_prompts SET "
                    "doc_path=:doc_path, model=:model, prompt_text=:prompt_text, "
                    "query=:query, run_date=:run_date, status='complete' "
                    "WHERE id=:id"
                ),
                {
                    "id": row_id,
                    "doc_path": doc_path,
                    "model": model,
                    "prompt_text": prompt_text,
                    "query": query,
                    "run_date": datetime.now(UTC).isoformat(),
                },
            )
        return True
    except Exception:  # noqa: BLE001 — finalize row failure returns False; prompt is written to disk but not tracked in DB
        return False


def _assemble_prompt(state: PromptDraftState) -> str:
    """Assemble full prompt from role identity + research questions + grounding anchor."""
    role = (state.get("role_identity") or "").strip()
    questions = (state.get("research_questions") or "").strip()
    template = state.get("template_text") or ""

    # Extract grounding_instructions block from TEMPLATE.md.
    # Must match the tag at the start of a line to skip inline backtick mentions
    # like "`<grounding_instructions>` block with a specific role identity narrative:"
    import re as _re

    open_tag = "<grounding_instructions>"
    close_tag = "</grounding_instructions>"
    m = _re.search(r"^<grounding_instructions>", template, _re.MULTILINE)
    start_idx = m.start() if m else -1
    end_idx = template.find(close_tag)
    if start_idx >= 0 and end_idx >= 0:
        anchor_block = template[start_idx : end_idx + len(close_tag)]
    else:
        anchor_block = f"{open_tag}\n{role}\n{close_tag}"

    # Splice role identity into the placeholder (first paragraph of grounding block)
    if role and "[ROLE IDENTITY" in anchor_block:
        lines = anchor_block.splitlines()
        result_lines: list[str] = []
        in_placeholder = False
        for line in lines:
            if "[ROLE IDENTITY" in line:
                in_placeholder = True
                result_lines.append(role)
                continue
            if in_placeholder:
                # Drop placeholder lines until we hit the closing instruction line
                if line.strip().startswith("Adapt the domain") or line.strip() == "":
                    if line.strip().startswith("Adapt the domain"):
                        continue
                    in_placeholder = False
                else:
                    continue
            result_lines.append(line)
        anchor_block = "\n".join(result_lines)

    parts: list[str] = []
    if questions:
        parts.append(questions)
        parts.append("")
    parts.append(anchor_block)

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def load_template_node(state: PromptDraftState) -> dict:
    """Read TEMPLATE.md and assign next registry ID from platform integration DB."""
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="draft", node="load_template", smoke=smoke)

    if smoke:
        registry_id = "smoke-R-0"
        template_text = (
            "<grounding_instructions>\nSmoke test grounding anchor.\n</grounding_instructions>"
        )
        log.debug(
            "node_exit",
            graph="draft",
            node="load_template",
            registry_id=registry_id,
            template_len=len(template_text),
            smoke=True,
        )
        return {
            "template_text": template_text,
            "registry_id": registry_id,
            "model_tier": _DEFAULT_MODEL,
            "confirmed": False,
            "role_identity": state.get("role_identity", ""),
            "research_questions": state.get("research_questions", ""),
            "output_path": state.get("output_path", ""),
            "stub_path": "",
            "prompt_text": "",
        }

    template_text = _read_template()
    project = os.environ.get("AIDO_PROJECT", "aido")

    # Use pre-allocated registry_id from cmd_draft (D6) to avoid double-allocation
    registry_id = state.get("registry_id", "")
    if not registry_id:
        registry_id = _get_next_registry_id(project)
        _create_draft_row(registry_id, project, "")

    log.info(
        "cli",
        msg=f"  [draft] Template loaded ({len(template_text)} chars). Registry ID: {registry_id}",
    )
    log.debug(
        "node_exit",
        graph="draft",
        node="load_template",
        registry_id=registry_id,
        template_len=len(template_text),
        smoke=False,
    )
    return {
        "template_text": template_text,
        "registry_id": registry_id,
        "model_tier": _DEFAULT_MODEL,
        "confirmed": False,
        "role_identity": state.get("role_identity", ""),
        "research_questions": state.get("research_questions", ""),
        "output_path": state.get("output_path", ""),
        "stub_path": "",
        "prompt_text": "",
    }


def draft_prompt_node(state: PromptDraftState) -> dict:
    """AskUserQuestion: collect role identity, research questions, model tier, output path."""
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="draft", node="draft_prompt", smoke=smoke)

    if smoke:
        import tempfile

        existing = state.get("output_path", "")
        if existing:
            output_path = existing
        else:
            tmp_dir = tempfile.mkdtemp(prefix="aido-smoke-")
            output_path = str(Path(tmp_dir) / "smoke-research.md")
        result = {
            "role_identity": "smoke-test researcher",
            "research_questions": "This is a smoke test — no real research questions.",
            "model_tier": "flash",
            "output_path": output_path,
            "confirmed": False,
        }
        log.debug(
            "node_exit",
            graph="draft",
            node="draft_prompt",
            model_tier=result["model_tier"],
            smoke=True,
        )
        return result

    from langgraph.types import interrupt as _interrupt

    current = {
        "role_identity": state.get("role_identity", ""),
        "research_questions": state.get("research_questions", ""),
        "model_tier": state.get("model_tier", _DEFAULT_MODEL),
        "output_path": state.get("output_path", ""),
    }

    answer = _interrupt(
        {
            "type": "draft_prompt",
            "message": "Please provide research prompt details (leave blank to keep current).",
            "fields": {
                "role_identity": {
                    "label": "Role identity",
                    "hint": "Domain-specific persona (e.g., 'principal engineer specializing in...')",
                    "current": current["role_identity"],
                },
                "research_questions": {
                    "label": "Research questions",
                    "hint": "Core questions this research should answer",
                    "current": current["research_questions"],
                },
                "model_tier": {
                    "label": "Model tier",
                    "hint": "pro | flash | deep-think | deep-research | opus",
                    "current": current["model_tier"],
                },
                "output_path": {
                    "label": "Output path",
                    "hint": "e.g., docs/research/my-topic.md",
                    "current": current["output_path"],
                },
            },
            "registry_id": state.get("registry_id", ""),
        }
    )

    if not isinstance(answer, dict):
        answer = {}

    result = {
        "role_identity": answer.get("role_identity") or current["role_identity"],
        "research_questions": answer.get("research_questions") or current["research_questions"],
        "model_tier": answer.get("model_tier") or current["model_tier"],
        "output_path": answer.get("output_path") or current["output_path"],
        "confirmed": False,
    }
    log.debug(
        "node_exit",
        graph="draft",
        node="draft_prompt",
        model_tier=result["model_tier"],
        smoke=False,
    )
    return result


def confirm_prompt_node(state: PromptDraftState) -> dict:
    """Show assembled prompt and ask user to confirm or revise."""
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="draft", node="confirm_prompt", smoke=smoke)

    if smoke:
        prompt_text = _assemble_prompt(state)
        log.debug("node_exit", graph="draft", node="confirm_prompt", confirmed=True, smoke=True)
        return {"confirmed": True, "prompt_text": prompt_text}

    from langgraph.types import interrupt as _interrupt

    prompt_text = _assemble_prompt(state)

    decision = _interrupt(
        {
            "type": "confirm_prompt",
            "message": (
                f"Assembled prompt:\n\n{prompt_text}\n\n"
                f"Output path: {state.get('output_path', '(not set)')}\n"
                f"Model: {state.get('model_tier', _DEFAULT_MODEL)}\n"
                f"Registry ID: {state.get('registry_id', '')}\n\n"
                "Enter 'confirm' to proceed or 'revise' to edit."
            ),
            "prompt_text": prompt_text,
            "options": ["confirm", "revise"],
        }
    )

    confirmed = str(decision).strip().lower() == "confirm"
    log.debug("node_exit", graph="draft", node="confirm_prompt", confirmed=confirmed, smoke=False)
    if confirmed:
        return {"confirmed": True, "prompt_text": prompt_text}
    return {"confirmed": False, "prompt_text": prompt_text}


def validate_model_node(state: PromptDraftState) -> dict:
    """Gate for high-cost models (deep-think, deep-research, opus). Requires explicit approval."""
    smoke = state.get("smoke_mode", False)
    model = state.get("model_tier", _DEFAULT_MODEL)
    log.debug("node_entry", graph="draft", node="validate_model", model=model, smoke=smoke)

    if smoke:
        log.debug("node_exit", graph="draft", node="validate_model", smoke=True)
        return {}

    from langgraph.types import interrupt as _interrupt

    if model not in _HIGH_GATE_MODELS:
        log.debug("node_exit", graph="draft", node="validate_model", gate=False, smoke=False)
        return {}

    _interrupt(
        {
            "type": "model_approval",
            "message": (
                f"Model '{model}' is a high-cost tier requiring explicit approval.\n"
                f"Registry ID: {state.get('registry_id', '')}\n"
                "Continue? (continue / abort)"
            ),
            "model": model,
            "options": ["continue", "abort"],
        }
    )
    log.debug("node_exit", graph="draft", node="validate_model", gate=True, smoke=False)
    return {}


def create_stub_and_insert_node(state: PromptDraftState) -> dict:
    """Create stub file and finalize research_prompts DB row. Fails open on DB error."""
    smoke = state.get("smoke_mode", False)
    log.debug("node_entry", graph="draft", node="create_stub", smoke=smoke)

    # TASK-0: build the stub via create_research_draft_stub then promote the
    # prompt into appendix_research_prompt (mode='draft') and lock the marker.
    # The new contract replaces the legacy writer's create_stub + locked appendix
    # write with a single create_research_draft_stub call + a write_region/switch.
    from aido.doc_contract import (
        RegionKind,
        create_research_draft_stub,
        is_stub,
        switch_region_kind,
        write_region,
    )

    output_path = state.get("output_path", "")
    if not output_path:
        raise ValueError("output_path is required but was not set")

    path = Path(output_path)

    if path.exists() and not is_stub(path):
        raise ValueError(
            f"{path} already exists and is not a stub. "
            "Use a different path or run 'aido research' to add a round."
        )

    registry_id = state.get("registry_id", "")
    model = state.get("model_tier", _DEFAULT_MODEL)
    date_str = datetime.now(UTC).strftime("%Y-%m-%d")
    prompt_text = state.get("prompt_text", "")

    path.parent.mkdir(parents=True, exist_ok=True)
    create_research_draft_stub(
        path,
        seed="",  # `aido draft` already has the finalized prompt; prompt_draft starts empty
        registry_id=registry_id,
        model=model,
        date_str=date_str,
        force=True,  # overwrite the empty/stub file that may already exist
    )
    # Promote the finalized prompt directly into appendix_research_prompt (mode=draft
    # lets us write to it once; then we flip the marker to IMMUTABLE so subsequent
    # default-mode writes raise KindViolation).
    final_appendix = (
        "## Appendix: Research Prompt\n\n"
        f"**Registry ID:** {registry_id}\n"
        f"**Model:** {model}\n"
        f"**Date:** {date_str}\n\n"
        f"---\n\n"
        f"{prompt_text}\n\n"
        "> **Feedback:**\n>\n> - <enter feedback here>\n"
    )
    write_region(
        path,
        "appendix_research_prompt",
        final_appendix,
        mode="draft",
        doc_kind="research",
    )
    switch_region_kind(path, "appendix_research_prompt", RegionKind.IMMUTABLE)

    if smoke:
        log.info("cli", msg=f"\n  [draft] Stub created: {path}")
        log.info("cli", msg=f"  [draft] Registry ID:  {registry_id}")
        log.info("cli", msg="  [draft] DB row:       skipped (smoke mode)")
        log.debug("node_exit", graph="draft", node="create_stub", stub_path=str(path), smoke=True)
        return {"stub_path": str(path)}

    project = os.environ.get("AIDO_PROJECT", "aido")
    questions = state.get("research_questions", "") or ""
    query = questions.split("\n")[0][:200]
    db_ok = _finalize_prompt_row(
        registry_id=registry_id,
        project=project,
        doc_path=str(path),
        model=model,
        prompt_text=prompt_text,
        query=query,
    )

    db_status = "finalized" if db_ok else "skipped (API unavailable)"
    log.info("cli", msg=f"\n  [draft] Stub created: {path}")
    log.info("cli", msg=f"  [draft] Registry ID:  {registry_id}")
    log.info("cli", msg=f"  [draft] DB row:       {db_status}")
    log.info("cli", msg="\nNext steps:")
    log.info("cli", msg=f"  aido research --stub {path}")
    log.info("cli", msg=f"  (or register manually as {registry_id})")
    log.debug("node_exit", graph="draft", node="create_stub", stub_path=str(path), smoke=False)

    return {"stub_path": str(path)}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------


def _route_after_confirm(state: PromptDraftState) -> str:
    """After confirm_prompt: proceed to validate_model or loop back to draft_prompt."""
    if state.get("confirmed"):
        return "validate_model"
    return "draft_prompt"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_prompt_draft_graph():
    """Build the prompt_draft_graph for 'aido draft'.

    Flow:
        START → load_template → draft_prompt → confirm_prompt
            → [revise: draft_prompt] → validate_model → create_stub → END
    """
    from aido.graphs import _get_checkpointer

    graph = StateGraph(PromptDraftState)

    graph.add_node("load_template", load_template_node)
    graph.add_node("draft_prompt", draft_prompt_node)
    graph.add_node("confirm_prompt", confirm_prompt_node)
    graph.add_node("validate_model", validate_model_node)
    graph.add_node("create_stub", create_stub_and_insert_node)

    graph.add_edge(START, "load_template")
    graph.add_edge("load_template", "draft_prompt")
    graph.add_edge("draft_prompt", "confirm_prompt")
    graph.add_conditional_edges(
        "confirm_prompt",
        _route_after_confirm,
        {"validate_model": "validate_model", "draft_prompt": "draft_prompt"},
    )
    graph.add_edge("validate_model", "create_stub")
    graph.add_edge("create_stub", END)

    return graph.compile(checkpointer=_get_checkpointer())
