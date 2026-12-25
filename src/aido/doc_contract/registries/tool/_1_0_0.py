"""Tool doc schema, version 1.0.0 (New Doc Kinds extension — TASK-0, D13 (b)).

Tool/CLI documentation shape. All-static flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="tool",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "installation": RegionKind.REPLACEABLE,
        "usage": RegionKind.REPLACEABLE,
        "reference": RegionKind.REPLACEABLE,
        "examples": RegionKind.REPLACEABLE,
        "revision_log": RegionKind.APPEND_ONLY,
    },
)
