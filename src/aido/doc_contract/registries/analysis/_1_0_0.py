"""Analysis doc schema, version 1.0.0 (New Doc Kinds extension — TASK-0, D13 (b)).

Tradeoff-analysis shape. All-static flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="analysis",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "context": RegionKind.REPLACEABLE,
        "options": RegionKind.REPLACEABLE,
        "recommendation": RegionKind.REPLACEABLE,
        "revision_log": RegionKind.APPEND_ONLY,
    },
)
