"""Register aido's platform integration substrate domains (TASK-0 T-06 / D-4 substrate-direct).

aido is a substrate *consumer*: it declares its domains via ``register_domain``
(an in-process ``platform.substrate.domains`` call — N-03) and lets the substrate
provision an isolated per-domain Postgres schema + base tables + app-role grants,
running under the ADMIN DSN (``AIDO_PLATFORM_ADMIN_DATABASE_URL``). aido's *own* tables
are then created inside those schemas by aido's Alembic chain (AD-1(b), T-09);
``register_domain`` owns only the schema, the substrate base tables
(``entities``/``edges``/``recall_log``), and the grants.

Domain decomposition (D-6 — two aido domains + the loop domain):

- ``aido`` — ``system-of-record``, keep-forever: reflection / experience /
  proposals / audit-log / feedback / ``research_prompts``.
- ``aido_obs`` — ``derived`` (``source_kind="aido_runs"``), storage-pressure
  retention: usage/telemetry + run-state + progress events. Declares a
  ``RetentionSpec`` on the highest-volume append-only table
  (``aido_obs.progress_events``, range-partitioned via pg_partman — audit AD-1,
  migration 0012) so the shared substrate retention engine governs
  eviction — aido runs no local eviction (N-05).
- ``loop`` — the TASK-0 RunTrace observability store; same substrate-direct path
  (loop-domain migration rides #245 / T-09).

Provisioning is an admin-DSN *bootstrap* action (like ``alembic upgrade``), invoked
before any store I/O. It is idempotent — every substrate DDL is ``IF NOT EXISTS`` —
so re-registration is a safe no-op re-provision.
"""

from __future__ import annotations

import os

from aido.optional_deps import platform_env, platform_env_name, require_platform

# The per-domain schema each aido table group lives in (D-6). Kept here as the
# single source of truth so the Alembic migrations (T-08 schema-qualification)
# and any consumer resolve the same schema for a given table.
SCHEMA_AIDO = "aido"  # system-of-record
SCHEMA_AIDO_OBS = "aido_obs"  # derived observability, retention-managed
SCHEMA_LOOP = "loop"  # TASK-0 RunTrace store
SCHEMA_CHECKPOINTS = "aido_checkpoints"  # LangGraph PostgresSaver carve-out (D-7)
SCHEMA_ANALYZER = "analyzer"  # TASK-0 unified self-improvement analyzer (derived)
LOOP_ARCHIVE_TARGET_ENV = "AIDO_LOOP_ARCHIVE_TARGET"
DEFAULT_LOOP_ARCHIVE_TARGET = "gdrive-crypt:substrate/loop"

#: Tables that live in the ``aido`` system-of-record schema.
AIDO_TABLES = frozenset(
    {
        "run_metrics",
        "improvement_proposals",
        "circuit_breaker",
        "experience_bank",
        "reflection_audit_log",
        "prompt_feedback",
        "doc_feedback",
        "doc_suggestions",
        "research_prompts",
        # TASK-0 T-03 — operational run-state + build/queue stores (SoR).
        # NB: the operational run record is ``run_status`` (status/registry/pause/
        # hot-config lifecycle), deliberately distinct from the ``aido_obs.runs``
        # RunTrace *telemetry* table — schema_for_table keys on the bare name, so the
        # two run tables must not share a name.
        "run_status",
        "build_manifests",
        "queue_items",
    }
)

#: Tables that live in the ``aido_obs`` derived-observability schema.
AIDO_OBS_TABLES = frozenset(
    {
        "runs",  # RunTrace telemetry (end-of-run cost/tokens) — NOT the operational run_status
        "token_events",
        # TASK-0 T-03 — append-only observability streams (BRIN on ts; retention-managed).
        "progress_events",
        "cli_telemetry",
        "spend_reports",
        "run_usage",  # parsed token/usage aggregates from the raw file logs (D-5→b)
    }
)

#: Tables that live in the ``loop`` schema (TASK-0 RunTrace).
LOOP_TABLES = frozenset({"loop_runs", "loop_run_summaries", "loop_events", "loop_archive_manifest"})

#: Tables that live in the ``analyzer`` schema. Grows over the analyzer
#: phases; Phase 1 introduces only the unified event log.
ANALYZER_TABLES = frozenset(
    {
        "analyzer_events",
        "analyzer_batch_state",
        "analyzer_findings",
        "analyzer_labels",
        "analyzer_recommendations",
        "analyzer_recommendation_labels",
        "analyzer_themes",
    }
)


def schema_for_table(table: str) -> str | None:
    """Return the Postgres schema a given aido table belongs to (D-6), else None.

    Used by the schema-qualified Alembic migrations (T-08): on Postgres a table is
    created in its domain schema; on SQLite (no schemas) the migration passes None.
    """
    if table in AIDO_TABLES:
        return SCHEMA_AIDO
    if table in AIDO_OBS_TABLES:
        return SCHEMA_AIDO_OBS
    if table in LOOP_TABLES:
        return SCHEMA_LOOP
    if table in ANALYZER_TABLES:
        return SCHEMA_ANALYZER
    return None


LOOP_DISTILLED_PROJECTION_ID = "aido.loop.distilled_projection"
LOOP_DISTILLED_PROJECTION_VERSION = "1.0.0"


def _register_loop_distilled_projection() -> str:
    """Register loop's prune-time summary backstop and return its versioned name.

    ``RetentionSpec`` accepts only a registered ``identifier@x.y.z`` reference, not a
    raw callable: a policy descriptor is persisted, and persisting code or a pickle
    is not safe. ``register_retention_adapter`` is idempotent for the same callable,
    so repeated ``_build_specs()`` calls re-register harmlessly.
    """
    register_retention_adapter = require_platform(
        "substrate.domains", feature="substrate domain registration"
    ).register_retention_adapter

    from aido.loop_retention import distilled_projection

    return register_retention_adapter(
        LOOP_DISTILLED_PROJECTION_ID,
        LOOP_DISTILLED_PROJECTION_VERSION,
        distilled_projection,
        kind="projection",
    )


def _build_specs():
    """Construct the (domain, DomainSpec) pairs. Imports platform integration lazily.

    Separated from registration so it is unit-testable without a live substrate.
    """
    DomainSpec = require_platform(
        "substrate.domains", feature="substrate domain registration"
    ).DomainSpec
    RelationSpec = require_platform(
        "substrate.domains", feature="substrate domain registration"
    ).RelationSpec
    RetentionSpec = require_platform(
        "substrate.domains", feature="substrate domain registration"
    ).RetentionSpec

    aido = DomainSpec(
        authority="system-of-record",
        relations=(RelationSpec(name="run_status", operations=frozenset({"select"})),),
    )

    aido_obs = DomainSpec(
        authority="derived",
        source_kind="aido_runs",
        relations=(
            RelationSpec(name="run_usage", operations=frozenset({"select"})),
            RelationSpec(name="progress_events", operations=frozenset({"select"})),
            RelationSpec(name="cli_telemetry", operations=frozenset({"select"})),
        ),
        retention=RetentionSpec(
            # audit AD-1 (option a): the highest-volume obs stream, range-partitioned by
            # ts via pg_partman (migration 0012). The retention engine archives
            # then DROPs the oldest partition under storage pressure. (Replaces the phantom
            # `log_lines` target obviated by D-5→(b).)
            partitioned_table=f"{SCHEMA_AIDO_OBS}.progress_events",
            partition_key="ts",
            retention_mode="storage_pressure",
            # archive_target wired at cutover once an rclone crypt remote is set;
            # policy is declared now so the substrate retention engine governs it.
            archive_target=None,
            priority=100,
        ),
    )

    loop = DomainSpec(
        authority="system-of-record",
        relations=(RelationSpec("loop_runs", operations=frozenset({"select"})),),
        retention=RetentionSpec(
            # TASK-0 AD-2(b): the substrate owns archive-then-drop and disk
            # monitoring; aido declares the loop policy and supplies the summary
            # backstop that must run before raw events are dropped.
            partitioned_table=f"{SCHEMA_LOOP}.loop_events",
            partition_key="ts",
            retention_mode="storage_pressure",
            archive_target=os.environ.get(LOOP_ARCHIVE_TARGET_ENV, DEFAULT_LOOP_ARCHIVE_TARGET),
            archive_format="parquet",
            distilled_projection=_register_loop_distilled_projection(),
            manifest_table="loop_archive_manifest",
            priority=0,
        ),
    )

    analyzer = DomainSpec(
        authority="derived",
        source_kind="loop_runs",
        relations=(
            RelationSpec("analyzer_events", operations=frozenset({"select", "insert"})),
            RelationSpec("analyzer_findings", operations=frozenset({"insert"})),
            RelationSpec(
                "analyzer_recommendations",
                operations=frozenset({"select", "insert", "update"}),
                update_columns=frozenset(
                    {
                        "severity",
                        "confidence",
                        "priority_score",
                        "occurrence_count",
                        "corroborated",
                        "last_seen",
                        "updated_at",
                        "triage_state",
                        "bd_ref",
                        "theme_id",
                        "parent_id",
                    }
                ),
            ),
            RelationSpec(
                "analyzer_batch_state",
                operations=frozenset({"select", "insert", "update"}),
                update_columns=frozenset(
                    {"watermark_finished_at", "watermark_run_id", "updated_at"}
                ),
            ),
            RelationSpec("analyzer_labels", operations=frozenset({"select", "insert"})),
            RelationSpec(
                "analyzer_themes",
                operations=frozenset({"select", "insert", "update"}),
                update_columns=frozenset({"bd_epic_ref"}),
            ),
        ),
        retention=RetentionSpec(
            # NB: analyzer_events (migration 0006) is not yet PARTITION BY RANGE — unlike
            # aido_obs.progress_events (audit AD-1 / 0012). Partitioning it is deferred to
            # the TASK-0 analyzer build (#243/#252), whose event schema is still
            # provisional; retention is not operative until archival is enabled,
            # so this declares intent without a live dependency. Points at a real table
            # (not a phantom), so it is not the F-01 class of bug.
            partitioned_table=f"{SCHEMA_ANALYZER}.analyzer_events",
            partition_key="ts",
            retention_mode="storage_pressure",
            archive_target=None,
            priority=100,
        ),
    )

    return [
        (SCHEMA_AIDO, aido),
        (SCHEMA_AIDO_OBS, aido_obs),
        (SCHEMA_LOOP, loop),
        (SCHEMA_ANALYZER, analyzer),
    ]


def register_domains() -> list:
    """Register every aido substrate domain, returning the DomainHandles.

    Idempotent admin-DSN bootstrap: provisions the ``aido`` / ``aido_obs`` / ``loop``
    schemas + base tables + app-role grants. Call once at startup/bootstrap before
    any store read/write. Fails fast (does not fall back to local files) if the
    substrate is unreachable, the backend is not Postgres, or platform integration is missing —
    surfacing the misconfiguration rather than silently degrading (AC4).
    """
    register_domain = require_platform(
        "substrate.domains", feature="substrate domain registration"
    ).register_domain

    handles = []
    for domain, spec in _build_specs():
        handles.append(register_domain(domain, spec))
    return handles


def describe_target(url: str) -> str:
    """A credential-safe one-line summary of a DSN's target (backend host/db, no password).

    So a cutover operator can eyeball *which* database provisioning will hit before
    running it — the anti-"silently on the wrong DB / on SQLite" check (c-sw-2 flag).
    """
    from sqlalchemy.engine import make_url

    u = make_url(url)
    if u.get_backend_name() == "sqlite":
        return f"sqlite (LOCAL FILE {u.database})"
    return f"{u.get_backend_name()} host={u.host or '?'} db={u.database or '?'}"


def assert_substrate_target() -> None:
    """Fail fast (before any provisioning) if the admin DSN doesn't resolve to Postgres.

    Guards the ``db_engine`` SQLite-fallback trap: if neither ``AIDO_PLATFORM_ADMIN_DATABASE_URL``
    nor the app DSN points at the substrate Postgres, the resolver silently falls back
    to a local SQLite file — the exact "not actually on the substrate" trap. Provisioning
    on SQLite is meaningless (no schemas), so refuse loudly instead.
    """
    from aido.db_engine import resolve_admin_url

    admin = resolve_admin_url()
    if not admin.startswith("postgresql"):
        raise RuntimeError(
            "Refusing to provision: the admin DSN resolves to a non-Postgres target "
            f"({describe_target(admin)}). Set {platform_env_name('ADMIN_DATABASE_URL')} (and "
            f"{platform_env_name('DATABASE_URL')}) to the substrate Postgres before bootstrap — the "
            "db_engine SQLite fallback would otherwise silently swallow this."
        )


def bootstrap_substrate() -> list:
    """Full admin-DSN provisioning sequence (cutover/bootstrap entry point).

    Runs under the admin role, before any store I/O: assert the target is the substrate
    Postgres (never the SQLite fallback), register the domains (schemas + base tables +
    grants), then provision the LangGraph checkpointer carve-out (``aido_checkpoints``
    schema + tables + grants — N-08). Alembic (``aido db migrate``, which creates aido's
    own tables inside the domain schemas) is run separately in the bootstrap runbook.
    Idempotent.
    """
    assert_substrate_target()
    handles = register_domains()
    from aido.graphs import bootstrap_checkpoints_schema

    bootstrap_checkpoints_schema()
    return handles


def is_substrate_configured() -> bool:
    """Return whether a substrate-specific PostgreSQL URL opts in to adapters."""
    return bool(platform_env("ADMIN_DATABASE_URL") or platform_env("DATABASE_URL"))
