"""Spec doc schema, version 1.0.0 (TASK-0 — spec doc kind).

Deliberation-free doc kind for already-decided work: the plan/design shape minus
Decisions/Options/Recommendation/Open Questions. Regions mirror
ai-harness/docs/specs/SPEC-TEMPLATE.md (canonical home; not copier-propagated).
All-static flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="spec",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "spec": RegionKind.REPLACEABLE,
        "approval_log": RegionKind.APPEND_ONLY,
    },
)
