"""Loop-contract doc schema, version 1.0.0 (TASK-0 T-2.1 — task-contract doc kind).

The authored surface a loop runs against: a Spec-Kit-isomorphic task contract
(goal + machine-checkable exit-criteria + scope + budgets/gate policy). Regions
mirror ``src/aido/templates/tools/loop-contract-TEMPLATE.md``. Registering the kind
lets ``aido validate-doc`` lint an authored contract at authoring time; the loop's
own :func:`aido.loop_contract.validate_contract` is the runtime ambiguity gate.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="loop-contract",
    regions={
        "goal": RegionKind.REPLACEABLE,
        "scope": RegionKind.REPLACEABLE,
        "exit_criteria": RegionKind.REPLACEABLE,
        "budgets_and_policy": RegionKind.REPLACEABLE,
        "approval_log": RegionKind.APPEND_ONLY,
    },
)
