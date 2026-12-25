"""Procedure doc schema, version 1.0.0 (TASK-0 initial contract).

Flat kinds — procedures are revised in place over time.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="procedure",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "steps": RegionKind.REPLACEABLE,
        "rationale": RegionKind.REPLACEABLE,
        "revision_log": RegionKind.APPEND_ONLY,
    },
)
