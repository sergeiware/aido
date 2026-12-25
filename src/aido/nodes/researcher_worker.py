"""TASK-0 Phase 3: unified researcher_worker node.

Dispatches to the Claude or Gemini researcher implementation based on the
model alias in ``current_worker_spec``, resolved via the model registry.
Closes TASK-0 AD-7: one node implementation per Stage-1 worker spec.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from aido.families import Family
from aido.node_calls import call_turn
from aido.research_config import resolve_spec_family

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.researcher_worker")


def researcher_worker(state: ResearchState, *, invoke=None) -> dict:
    """Unified Stage-1 researcher: dispatches to Claude or Gemini per worker spec.

    Reads ``current_worker_spec`` from state (set by the dispatch fan-out in
    ``_dispatch_t10_researchers``). Resolves the spec's model alias via the
    registry to determine the provider family, then delegates to the matching
    implementation — ``researcher_node`` for Claude-family models, or
    ``gemini_researcher_node`` for Gemini-family models.
    """
    spec = state.get("current_worker_spec") or {}
    model = spec.get("model", ["sonnet"])
    if isinstance(model, list):
        model = model[0] if model else "sonnet"

    family = resolve_spec_family({**spec, "model": model})
    if family is Family.GEMINI:
        log.info("researcher_worker_gemini", model=model)
        from aido.nodes.research import gemini_researcher_node

        return gemini_researcher_node(state)

    if family is Family.CODEX:
        prompt = state.get("search_prompt") or state.get("research_prompt", "")
        response = call_turn(invoke, prompt, family=family, model=model, effort=spec.get("effort"))
        return {
            "researcher_draft": response.content,
            "research_status_parsed": {
                "stop_reason": "satisfied" if response.success else "blocked",
                "confidence": 0.5 if response.success else 0.0,
                "coverage": 0.5 if response.success else 0.0,
                "remaining_gaps": "",
                "notes": response.error or "",
            },
        }
    if family is not Family.CLAUDE:
        raise ValueError(f"No researcher worker is registered for family {family.value}")
    log.info("researcher_worker_claude", model=model)
    from aido.nodes.researcher import researcher_node

    return researcher_node(state)
