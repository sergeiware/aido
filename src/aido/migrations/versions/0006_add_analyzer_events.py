"""Add the analyzer unified event log (TASK-0 Phase 1).

analyzer_events is the ingestion contract: one row per normalized RunTrace
observation / divergence record / aido-telemetry event, in the ``analyzer``
domain schema (register_domain provisions the schema; aido's Alembic — under the
admin DSN — creates this table, AD-1(b)). Schema-qualified on Postgres, unqualified
on SQLite (tests).

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, has_table, table_schema

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    ensure_schemas()
    s = table_schema("analyzer_events")

    if not has_table("analyzer_events"):
        op.create_table(
            "analyzer_events",
            sa.Column("event_id", sa.Text(), nullable=False),
            # source: runtrace | aido_telemetry | divergence | observation
            sa.Column("source", sa.Text(), nullable=False),
            sa.Column("type", sa.Text(), nullable=False),
            sa.Column("run_id", sa.Text()),
            sa.Column("doc_id", sa.Text()),
            sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
            sa.Column("attributes", sa.JSON(), nullable=False, server_default="{}"),
            sa.Column("content_ref", sa.Text()),
            sa.PrimaryKeyConstraint("event_id"),
            schema=s,
        )
        op.create_index("ix_analyzer_events_run_id", "analyzer_events", ["run_id"], schema=s)
        op.create_index("ix_analyzer_events_ts", "analyzer_events", ["ts"], schema=s)
        op.create_index("ix_analyzer_events_source", "analyzer_events", ["source"], schema=s)


def downgrade() -> None:
    s = table_schema("analyzer_events")
    op.drop_index("ix_analyzer_events_source", table_name="analyzer_events", schema=s)
    op.drop_index("ix_analyzer_events_ts", table_name="analyzer_events", schema=s)
    op.drop_index("ix_analyzer_events_run_id", table_name="analyzer_events", schema=s)
    op.drop_table("analyzer_events", schema=s)
