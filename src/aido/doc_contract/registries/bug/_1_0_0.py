"""Bug doc schema, version 1.0.0 (TASK-0 initial contract).

Flat kinds — no mode-dependent regions.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="bug",
    regions={
        "summary": RegionKind.REPLACEABLE,
        "reproduction": RegionKind.REPLACEABLE,
        "root_cause": RegionKind.REPLACEABLE,
        "fix_log": RegionKind.APPEND_ONLY,
        "appendix_evidence": RegionKind.IMMUTABLE,
    },
)
