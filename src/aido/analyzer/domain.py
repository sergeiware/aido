"""Analyzer substrate-domain registration (TASK-0 Phase 1, T-1.0).

The analyzer is a substrate consumer: it registers a ``derived`` domain
(``source_kind="loop_runs"``) with a storage-pressure ``RetentionSpec`` on its
high-volume ``analyzer_events`` log. ``register_domain`` (admin DSN) provisions the
``analyzer`` schema + base tables + grants; aido's Alembic (revision 0006, admin
DSN) creates ``analyzer_events`` inside it (AD-1(b)); runtime read/write is
consumer-owned direct SQL via the schema the ``DomainHandle`` names.
"""

from __future__ import annotations

from aido.optional_deps import require_platform
from aido.substrate_domains import SCHEMA_ANALYZER, _build_specs


def analyzer_spec():
    """The analyzer ``DomainSpec`` (derived + storage-pressure RetentionSpec)."""
    return dict(_build_specs())[SCHEMA_ANALYZER]


def register_analyzer_domain():
    """Register the ``analyzer`` substrate domain and return its ``DomainHandle``.

    Fails fast on a non-Postgres backend — ``register_domain`` raises the
    substrate's Postgres-required error (no SQLite fallback), matching TASK-0
    D-2. Idempotent (re-registration re-provisions with ``IF NOT EXISTS`` DDL).
    """
    register_domain = require_platform(
        "substrate.domains", feature="analyzer domain registration"
    ).register_domain

    return register_domain(SCHEMA_ANALYZER, analyzer_spec())
