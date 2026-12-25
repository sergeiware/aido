"""Plan doc schema, version 1.0.0 (TASK-0 initial contract).

Regions per design § Mode-determination contract:

- overview                 — REPLACEABLE
- decisions                — REPLACEABLE (flat per D14 "middle"; no approval freeze —
                              decisions stay amendable across rounds; the trail is
                              preserved by append-only feedback_rounds/approval_log + git)
- task_breakdown           — REPLACEABLE
- feedback_rounds          — APPEND_ONLY
- approval_log             — APPEND_ONLY

(The decision_options_archive region was removed 2026-06-04: post-approval
restructuring is dropped — rejected options stay inline in the decisions region.
D14 "middle" 2026-06-05 dropped the decisions ModeDependentKind approval-freeze;
only audit round_{N}_findings + research appendix_research_prompt keep it.)
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="plan",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "decisions": RegionKind.REPLACEABLE,
        "task_breakdown": RegionKind.REPLACEABLE,
        "feedback_rounds": RegionKind.APPEND_ONLY,
        "approval_log": RegionKind.APPEND_ONLY,
    },
)
