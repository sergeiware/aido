"""TASK-0 Phase 1 T-1.0 — analyzer substrate domain registration.

Unit-level (register_domain mocked, no live substrate): the analyzer DomainSpec is
derived + source_kind=loop_runs with a storage-pressure RetentionSpec on
analyzer_events, and register_analyzer_domain calls register_domain("analyzer", spec).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from aido.analyzer import domain


@pytest.mark.requires_platform_integration
def test_analyzer_spec_is_derived_with_retention():
    spec = domain.analyzer_spec()
    assert spec.authority == "derived"
    assert spec.source_kind == "loop_runs"
    assert spec.retention is not None
    assert spec.retention.partitioned_table == "analyzer.analyzer_events"
    assert spec.retention.partition_key == "ts"
    assert spec.retention.retention_mode == "storage_pressure"


@pytest.mark.requires_platform_integration
def test_register_analyzer_domain_registers_analyzer():
    calls = []

    def _fake_register(name, spec):
        calls.append((name, spec))
        return f"handle:{name}"

    with patch("example_platform.substrate.domains.register_domain", _fake_register):
        handle = domain.register_analyzer_domain()

    assert calls[0][0] == "analyzer"
    assert calls[0][1].authority == "derived"
    assert handle == "handle:analyzer"


@pytest.mark.requires_platform_integration
def test_register_analyzer_domain_fails_fast():
    # T-1.0 failure path: a non-Postgres backend surfaces register_domain's error
    # (no SQLite fallback).
    def _boom(name, spec):
        raise RuntimeError("Postgres required")

    with patch("example_platform.substrate.domains.register_domain", _boom):
        with pytest.raises(RuntimeError, match="Postgres required"):
            domain.register_analyzer_domain()
