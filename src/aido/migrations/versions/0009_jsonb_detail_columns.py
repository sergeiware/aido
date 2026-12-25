"""Converge the T-03 detail/tail columns to ``jsonb`` on Postgres (TASK-0 — F-02).

Migration 0008 originally emitted ``sa.JSON()``, which compiles to Postgres ``json``
(raw text — not GIN-``@>``-indexable, no equality operator, no generated-column
promotion path). The research-grounded data model requires ``jsonb``. Migration 0008
is now amended to emit ``jsonb`` at creation for fresh DBs; this migration converts the
columns on any DB that already applied the old 0008 (the box), so both paths converge.

Postgres-only (SQLite has a single ``JSON`` affinity — no-op there). ``USING col::jsonb``
is a no-op when a column is already ``jsonb`` (fresh DBs), so this is idempotent and
safe to run on both the box and a fresh install. Tables are empty of file-store data
(accessors not yet rewired), so the rewrite is trivial.

Revision ID: 0009
Revises: 0008
Create Date: 2026-07-17
"""

from __future__ import annotations

from alembic import op

from aido.migrations._schema import is_pg, table_schema

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

# (table, column) pairs whose type is JSONB in the finalized data model.
_JSONB_COLUMNS = (
    ("run_status", "detail"),
    ("run_status", "hot_config"),
    ("build_manifests", "phase_outputs"),
    ("build_manifests", "go_config"),
    ("build_manifests", "runs"),
    ("queue_items", "spec"),
    ("progress_events", "payload"),
    ("cli_telemetry", "detail"),
    ("spend_reports", "detail"),
)


def upgrade() -> None:
    if not is_pg():
        return
    conn = op.get_bind()
    for table, column in _JSONB_COLUMNS:
        schema = table_schema(table)
        qualified = f'"{schema}"."{table}"' if schema else f'"{table}"'
        conn.exec_driver_sql(
            f'ALTER TABLE {qualified} ALTER COLUMN "{column}" TYPE jsonb USING "{column}"::jsonb'
        )


def downgrade() -> None:
    if not is_pg():
        return
    conn = op.get_bind()
    for table, column in _JSONB_COLUMNS:
        schema = table_schema(table)
        qualified = f'"{schema}"."{table}"' if schema else f'"{table}"'
        conn.exec_driver_sql(
            f'ALTER TABLE {qualified} ALTER COLUMN "{column}" TYPE json USING "{column}"::json'
        )
