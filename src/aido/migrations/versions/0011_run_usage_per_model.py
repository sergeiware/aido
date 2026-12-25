"""Reshape ``aido_obs.run_usage`` to the log-derived per-model aggregate (TASK-0 T-03).

The 0008 shape (PK ``thread_id``+``node``, cache-token columns) did not match its actual
data source: ``parse_run_log`` aggregates the diagnostic run log, which records per-call
``backend:model`` + ``tokens=Nin/Nout`` — no ``node``, no cache-token breakdown (those
live in RunTrace ``aido_obs.token_events``, which run_usage complements, not duplicates).

Reshape to one row per ``(thread_id, model)`` — the log's true granularity — with summed
token/call/error/elapsed aggregates + an estimated ``cost_usd``. The table was empty
everywhere (accessor not yet wired), so a drop+recreate is clean.

Revision ID: 0011
Revises: 0010
Create Date: 2026-07-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import has_table, table_schema

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    schema = table_schema("run_usage")
    if has_table("run_usage"):
        op.drop_table("run_usage", schema=schema)
    op.create_table(
        "run_usage",
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("backend", sa.Text(), server_default=""),
        sa.Column("input_tokens", sa.Integer(), server_default="0"),
        sa.Column("output_tokens", sa.Integer(), server_default="0"),
        sa.Column("calls", sa.Integer(), server_default="0"),
        sa.Column("errors", sa.Integer(), server_default="0"),
        sa.Column("elapsed_s", sa.Float(), server_default="0"),
        sa.Column("cost_usd", sa.Float(), server_default="0"),
        sa.Column("ts", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("thread_id", "model"),
        schema=schema,
    )


def downgrade() -> None:
    schema = table_schema("run_usage")
    if has_table("run_usage"):
        op.drop_table("run_usage", schema=schema)
    # Restore the 0008 shape.
    op.create_table(
        "run_usage",
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("node", sa.Text(), nullable=False, server_default=""),
        sa.Column("model", sa.Text()),
        sa.Column("input_tokens", sa.Integer(), server_default="0"),
        sa.Column("output_tokens", sa.Integer(), server_default="0"),
        sa.Column("cache_read_tokens", sa.Integer(), server_default="0"),
        sa.Column("cache_creation_tokens", sa.Integer(), server_default="0"),
        sa.Column("cost_usd", sa.Float(), server_default="0"),
        sa.Column("ts", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("thread_id", "node"),
        schema=schema,
    )
