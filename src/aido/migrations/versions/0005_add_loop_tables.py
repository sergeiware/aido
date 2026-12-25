"""Fold the loop_* RunTrace tables into Alembic (TASK-0 T-09).

Previously these four tables were created imperatively by
``run_trace.ensure_schema`` (raw ``CREATE TABLE IF NOT EXISTS``), outside Alembic.
T-09 makes Alembic the single owner of every aido-owned table, so the loop
observability store is defined here. Dual-dialect: ``op.create_table`` renders
AUTOINCREMENT on SQLite and IDENTITY/serial on Postgres.

Idempotent: guarded on the inspector so an existing DB (already carrying the
tables from the old imperative path) is a no-op.

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, has_table, table_schema

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    ensure_schemas()
    s = table_schema("loop_runs")  # all loop_* share the "loop" schema on Postgres

    if not has_table("loop_runs"):
        op.create_table(
            "loop_runs",
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("contract_name", sa.Text(), nullable=False),
            sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'running'")),
            sa.Column("started_at", sa.DateTime(), nullable=False),
            sa.Column("finished_at", sa.DateTime()),
            sa.Column("config_json", sa.Text()),
            sa.Column("budget_json", sa.Text()),
            sa.PrimaryKeyConstraint("run_id"),
            schema=s,
        )

    if not has_table("loop_run_summaries"):
        op.create_table(
            "loop_run_summaries",
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("outcome", sa.Text()),
            sa.Column("verifier_pass_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("verifier_fail_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("autonomy_decision_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("gate_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("escalation_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("total_input_tokens", sa.Integer()),
            sa.Column("total_output_tokens", sa.Integer()),
            sa.Column("failure_taxonomy_json", sa.Text()),
            sa.Column("distilled_at", sa.DateTime(), nullable=False),
            sa.PrimaryKeyConstraint("run_id"),
            schema=s,
        )

    if not has_table("loop_events"):
        op.create_table(
            "loop_events",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("ts", sa.DateTime(), nullable=False),
            sa.Column("dotted_order", sa.Text(), nullable=False),
            sa.Column("obs_type", sa.Text(), nullable=False),
            sa.Column("name", sa.Text(), nullable=False),
            sa.Column("attributes_json", sa.Text()),
            sa.PrimaryKeyConstraint("id"),
            schema=s,
        )
        op.create_index(
            "ix_loop_events_run_order", "loop_events", ["run_id", "dotted_order"], schema=s
        )

    if not has_table("loop_archive_manifest"):
        op.create_table(
            "loop_archive_manifest",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Text()),
            sa.Column("ts_range_start", sa.DateTime()),
            sa.Column("ts_range_end", sa.DateTime()),
            sa.Column("archive_path", sa.Text(), nullable=False),
            sa.Column("content_sha256", sa.Text(), nullable=False),
            sa.Column("row_count", sa.Integer()),
            sa.Column("schema_version", sa.Text()),
            sa.Column("archived_at", sa.DateTime(), nullable=False),
            sa.PrimaryKeyConstraint("id"),
            schema=s,
        )


def downgrade() -> None:
    s = table_schema("loop_runs")
    op.drop_table("loop_archive_manifest", schema=s)
    op.drop_index("ix_loop_events_run_order", table_name="loop_events", schema=s)
    op.drop_table("loop_events", schema=s)
    op.drop_table("loop_run_summaries", schema=s)
    op.drop_table("loop_runs", schema=s)
