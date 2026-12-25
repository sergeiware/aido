"""TASK-0 T-09 — Alembic is the single owner of every aido-owned table.

``db_engine.init_schema`` runs the full Alembic chain against an injected
connection, so a fresh DB gets *every* table — reflection, usage, and the
``loop_*`` observability tables (folded into Alembic in revision 0005) — without
any module-private raw ``CREATE TABLE`` DDL.
"""

from __future__ import annotations

from sqlalchemy import create_engine, inspect
from sqlalchemy.pool import StaticPool

from aido.db_engine import init_schema

# Every aido-owned table Alembic must create — reflection + usage (0001–0004)
# plus the loop_* observability store (0005). If any is missing after
# init_schema, the single-owner migration chain is incomplete.
_EXPECTED_TABLES = {
    # reflection / self-improvement
    "run_metrics",
    "improvement_proposals",
    "circuit_breaker",
    "experience_bank",
    "reflection_audit_log",
    "prompt_feedback",
    "doc_feedback",
    "doc_suggestions",
    "research_prompts",
    # usage / telemetry
    "runs",
    "token_events",
    # loop observability (folded into Alembic by 0005)
    "loop_runs",
    "loop_run_summaries",
    "loop_events",
    "loop_archive_manifest",
}


def _memory_engine():
    return create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


def test_init_schema_creates_every_aido_table():
    engine = _memory_engine()
    try:
        init_schema(engine)
        tables = set(inspect(engine).get_table_names())
        missing = _EXPECTED_TABLES - tables
        assert not missing, f"init_schema left tables uncreated: {sorted(missing)}"
    finally:
        engine.dispose()


def test_init_schema_is_idempotent():
    engine = _memory_engine()
    try:
        init_schema(engine)
        # A second run must be a clean no-op (alembic sees head already applied).
        init_schema(engine)
        tables = set(inspect(engine).get_table_names())
        assert tables >= _EXPECTED_TABLES
    finally:
        engine.dispose()


def test_init_schema_creates_loop_tables():
    # Focused guard: the loop_* store is now Alembic-owned (0005), not created by
    # run_trace.ensure_schema's raw DDL.
    engine = _memory_engine()
    try:
        init_schema(engine)
        tables = set(inspect(engine).get_table_names())
        assert {"loop_runs", "loop_events", "loop_run_summaries", "loop_archive_manifest"} <= tables
    finally:
        engine.dispose()
