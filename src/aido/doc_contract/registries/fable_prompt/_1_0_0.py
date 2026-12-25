"""Fable-prompt doc schema, version 1.0.0 (TASK-0 — fable-prompt doc kind).

Reusable Fable-coordinator launch scaffold. Regions mirror the canonical STUB at
ai-harness/docs/prompts/orchestrator/STUB.md. All-static flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="fable-prompt",
    regions={
        "context": RegionKind.IMMUTABLE,
        "body": RegionKind.REPLACEABLE,
        "appendix_subagent_frontmatter": RegionKind.REPLACEABLE,
        "run_history": RegionKind.APPEND_ONLY,
    },
)
