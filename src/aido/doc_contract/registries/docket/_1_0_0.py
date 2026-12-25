"""Docket doc schema, version 1.0.0 (TASK-0 — docket doc kind).

Per-repository work review and autonomous-batch tracker. Regions mirror the
canonical template in ai-harness/docs/docket/ (not copier-propagated); repos
see it via the TASK-0 symlink mechanism. All-static flat kinds (D14): no
ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="docket",
    regions={
        "review_queue": RegionKind.REPLACEABLE,
        "autonomous_batch": RegionKind.REPLACEABLE,
        "provenance_log": RegionKind.APPEND_ONLY,
    },
)
