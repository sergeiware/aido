"""TASK-0 T-08 — aido tables are schema-qualified to their D-6 domain schema.

Two layers:
- Unit (always runs): the ``migrations._schema`` helpers map each table to the
  right schema on Postgres and to ``None`` on SQLite (so the same migrations run
  on both dialects).
- Live catalog guard (skips without ``AIDO_LIVE_POSTGRES_TESTS=1`` + a Postgres
  substrate admin DSN): after ``register_domains`` + ``init_schema`` under the
  admin DSN, every aido table lives in its domain schema and none is left in
  ``public``. Explicit opt-in only (mirrors ``test_checkpoint_recovery.py``) —
  DSN presence alone is not a safe gate on a machine where it's always ambient
  (e.g. Doppler-loaded), which let this race against other concurrent
  sessions' live-DB activity in routine test runs. Runs at cutover.
"""

from __future__ import annotations

import importlib
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from aido.migrations import _schema

# Capture these before the autouse DB-isolation fixture clears all ambient
# substrate routing variables. The live catalog guard restores them in its own
# test body; every other test remains hermetic.
_LIVE_ADMIN_DATABASE_URL = os.environ.get("AIDO_PLATFORM_ADMIN_DATABASE_URL")
_LIVE_DATABASE_URL = os.environ.get("AIDO_PLATFORM_DATABASE_URL")


def _fake_bind(dialect_name: str):
    return SimpleNamespace(dialect=SimpleNamespace(name=dialect_name))


def test_table_schema_on_postgres_maps_domains():
    with patch("aido.migrations._schema.op.get_bind", lambda: _fake_bind("postgresql")):
        assert _schema.table_schema("run_metrics") == "aido"
        assert _schema.table_schema("experience_bank") == "aido"
        assert _schema.table_schema("runs") == "aido_obs"
        assert _schema.table_schema("token_events") == "aido_obs"
        assert _schema.table_schema("loop_events") == "loop"
        assert _schema.fk_target("run_metrics", "run_id") == "aido.run_metrics.run_id"
        assert _schema.fk_target("runs", "run_id") == "aido_obs.runs.run_id"


def test_table_schema_on_sqlite_is_none():
    with patch("aido.migrations._schema.op.get_bind", lambda: _fake_bind("sqlite")):
        assert _schema.table_schema("run_metrics") is None
        assert _schema.table_schema("loop_events") is None
        # Unqualified FK target on SQLite (no schema prefix).
        assert _schema.fk_target("run_metrics", "run_id") == "run_metrics.run_id"


def test_loop_retention_migration_partitions_schema_qualified_event_log():
    """The RetentionSpec target must be a real range-partitioned loop table."""
    revision = importlib.import_module("aido.migrations.versions.0013_partition_loop_events")
    connection = Mock(dialect=SimpleNamespace(name="postgresql"))
    context = SimpleNamespace(config=SimpleNamespace(attributes={}))
    with (
        patch.object(_schema.op, "get_bind", return_value=connection),
        patch.object(_schema.op, "get_context", return_value=context),
    ):
        revision.upgrade()

    statements = [call.args[0] for call in connection.exec_driver_sql.call_args_list]
    assert any(
        'CREATE TABLE "loop".loop_events' in sql and "PARTITION BY RANGE (ts)" in sql
        for sql in statements
    )
    assert any("partman.create_parent" in sql and "'loop.loop_events'" in sql for sql in statements)


def test_jsonb_helper_renders_jsonb_on_postgres_json_on_sqlite():
    """F-02 guard: the detail/tail columns must be Postgres ``jsonb``, not ``json``.

    ``sa.JSON()`` alone compiles to ``json`` on Postgres (raw text, not GIN-indexable);
    the ``jsonb()`` helper must render ``JSONB`` on Postgres and keep ``JSON`` on SQLite.
    """
    from sqlalchemy.dialects import postgresql, sqlite

    t = _schema.jsonb()
    assert t.compile(dialect=postgresql.dialect()) == "JSONB"
    assert t.compile(dialect=sqlite.dialect()) == "JSON"


# --- Live catalog guard (cutover) ---

_EXPECTED = {
    "aido": {
        "run_metrics",
        "improvement_proposals",
        "circuit_breaker",
        "experience_bank",
        "reflection_audit_log",
        "prompt_feedback",
        "doc_feedback",
        "doc_suggestions",
        "research_prompts",
        # T-03 file-store tables (migration 0008)
        "run_status",
        "build_manifests",
        "queue_items",
    },
    "aido_obs": {
        "runs",
        "token_events",
        # T-03 append-only obs streams + usage aggregates (migration 0008)
        "progress_events",
        "cli_telemetry",
        "spend_reports",
        "run_usage",
    },
    "loop": {"loop_runs", "loop_run_summaries", "loop_events", "loop_archive_manifest"},
}


def _restore_live_admin_dsn(monkeypatch) -> None:
    """Restore collection-time live substrate DSNs after test env isolation."""
    if _LIVE_ADMIN_DATABASE_URL:
        monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", _LIVE_ADMIN_DATABASE_URL)
    if _LIVE_DATABASE_URL:
        monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", _LIVE_DATABASE_URL)


def test_live_catalog_restores_admin_dsn_after_db_isolation(monkeypatch):
    """The live guard must restore DSNs captured before fixture setup."""
    captured_admin_dsn = "postgresql://admin@localhost/aido"
    captured_database_dsn = "postgresql://app@localhost/aido"
    assert os.environ.get("AIDO_PLATFORM_ADMIN_DATABASE_URL") is None
    assert os.environ.get("AIDO_PLATFORM_DATABASE_URL") is None
    monkeypatch.setitem(globals(), "_LIVE_ADMIN_DATABASE_URL", captured_admin_dsn)
    monkeypatch.setitem(globals(), "_LIVE_DATABASE_URL", captured_database_dsn)

    _restore_live_admin_dsn(monkeypatch)

    assert os.environ.get("AIDO_PLATFORM_ADMIN_DATABASE_URL") == captured_admin_dsn
    assert os.environ.get("AIDO_PLATFORM_DATABASE_URL") == captured_database_dsn


@pytest.mark.skipif(
    not _LIVE_ADMIN_DATABASE_URL or os.environ.get("AIDO_LIVE_POSTGRES_TESTS") != "1",
    reason="set AIDO_LIVE_POSTGRES_TESTS=1 (with a substrate admin DSN) to run the live "
    "catalog guard — cutover-only; DSN presence alone is not a safe gate, since an "
    "ambient DSN (e.g. Doppler-loaded) makes this run on every routine invocation and "
    "race with any other concurrent session's live-DB test/migration activity",
)
def test_live_catalog_places_every_table_in_its_domain_schema(monkeypatch):
    from sqlalchemy import create_engine, text

    from aido.db_engine import init_schema, resolve_admin_url
    from aido.substrate_domains import register_domains

    _restore_live_admin_dsn(monkeypatch)
    register_domains()  # provision the domain schemas + grants (admin DSN)
    engine = create_engine(resolve_admin_url().replace("postgresql+psycopg://", "postgresql://"))
    try:
        init_schema(engine)
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT table_schema, table_name FROM information_schema.tables "
                    "WHERE table_name = ANY(:names)"
                ),
                {"names": sorted({t for ts in _EXPECTED.values() for t in ts})},
            ).fetchall()
        placement = {name: schema for schema, name in rows}
        for schema, tables in _EXPECTED.items():
            for table in tables:
                assert placement.get(table) == schema, (
                    f"{table} in {placement.get(table)!r}, expected {schema!r}"
                )
    finally:
        engine.dispose()
