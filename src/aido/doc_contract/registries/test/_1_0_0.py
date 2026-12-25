"""Test doc schema, version 1.0.0 (New Doc Kinds extension — TASK-0, D13 (b)).

General (programmatic) testing shape — absorbs the thin unit-tests.md (D15); the
manual/non-programmatic UAT format stays specialized outside the contract. All-static
flat kinds (D14): no ModeDependentKind.
"""

from __future__ import annotations

from aido.doc_contract.region_registry import RegionKind, RegionRegistry

REGISTRY = RegionRegistry(
    doc_kind="test",
    regions={
        "overview": RegionKind.REPLACEABLE,
        "setup": RegionKind.REPLACEABLE,
        "scenarios": RegionKind.REPLACEABLE,
        "expected_results": RegionKind.REPLACEABLE,
        "results_log": RegionKind.APPEND_ONLY,
    },
)
