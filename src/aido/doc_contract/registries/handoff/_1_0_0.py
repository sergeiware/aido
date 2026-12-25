"""Handoff doc schema, version 1.0.0 (New Doc Kinds extension — TASK-0, D13 (b)).

Session/work handoff shape. All-static flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="handoff",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "current_state": RegionKind.REPLACEABLE,
        "context": RegionKind.REPLACEABLE,
        "next_steps": RegionKind.REPLACEABLE,
        "open_items": RegionKind.REPLACEABLE,
        "handoff_log": RegionKind.APPEND_ONLY,
    },
)
