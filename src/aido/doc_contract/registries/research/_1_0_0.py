"""Research doc schema, version 1.0.0 (TASK-0 initial contract).

Regions:
- context                  — IMMUTABLE (original framing, frozen after stub)
- body                     — REPLACEABLE (LLM synthesis writes here; verify_and_remediate runs first)
- ambiguous_items          — REPLACEABLE (verify node appends; user removes resolved)
- appendix_research_prompt — ModeDependentKind: default IMMUTABLE; mode="draft" REPLACEABLE.
                              `aido draft research` graphs pass mode="draft" during the
                              drafting cycle (the prompt is iterated by user feedback);
                              after finalize_draft_node copies the prompt into this region
                              for the last time, subsequent default-mode writes raise
                              KindViolation. Matches the N-CV-1 transition in the design doc.
- prompt_draft             — REPLACEABLE (only present in `aido draft research` stubs;
                              accumulates the seed → LLM-expanded draft → revisions cycle;
                              finalize_draft_node copies its content into
                              appendix_research_prompt and the region can be left in place
                              or stripped — both are harmless for downstream aido research.)
- run_history              — APPEND_ONLY

Frontmatter is NOT a region — use update_frontmatter_field() for YAML fields.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import ModeDependentKind, RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="research",
    regions={
        "context": RegionKind.IMMUTABLE,
        "body": RegionKind.REPLACEABLE,
        "ambiguous_items": RegionKind.REPLACEABLE,
        "appendix_research_prompt": ModeDependentKind(
            default=RegionKind.IMMUTABLE,
            modes={"draft": RegionKind.REPLACEABLE},
        ),
        "prompt_draft": RegionKind.REPLACEABLE,
        "run_history": RegionKind.APPEND_ONLY,
    },
)
