"""Spec doc schema, version 2.0.0.

Same regions as 1.0.0. The sections inside them follow ai-harness docs/specs/SPEC-TEMPLATE.md,
and the validator in ai-harness checks that they are complete.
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
