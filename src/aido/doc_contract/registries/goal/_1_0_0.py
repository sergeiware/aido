"""Goal doc schema, version 1.0.0 (TASK-0 — goal doc kind).

Goal documents are one-shot compiled artifacts whose canonical STUB deliberately
has no region markers. Its sole ``body`` region therefore models the complete
document as REPLACEABLE without introducing marker syntax or a new RegionKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="goal",
    regions={"body": RegionKind.REPLACEABLE},
)
