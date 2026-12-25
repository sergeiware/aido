"""Design doc schema, version 1.0.0 (TASK-0 initial contract).

Regions mirror plan-doc structure. `decisions` is flat REPLACEABLE (D14 "middle",
2026-06-05 — no approval freeze; decisions stay amendable, the trail is preserved by
append-only feedback_rounds/approval_log + git).
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="design",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "decisions": RegionKind.REPLACEABLE,
        "feedback_rounds": RegionKind.APPEND_ONLY,
        "approval_log": RegionKind.APPEND_ONLY,
    },
)
