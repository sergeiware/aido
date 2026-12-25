"""Add the T-03 file-store tables (TASK-0 — ~/.aido JSON/file stores → Postgres).

Research-grounded data model (docs/research/aido-file-store-postgres-data-model.md):
typed hot columns + a JSONB tail per entity; append-only observability streams get
their own tables with BRIN(ts); never a generic key-value/EAV table.

- ``aido.run_status``    — ONE run-lifecycle row: consolidates status/ + runs.json +
  latest.json + pause/ + hot-config/. Typed hot columns + JSONB ``detail``/``hot_config``.
  (Distinct from ``aido_obs.runs``, which is end-of-run RunTrace *telemetry*.)
- ``aido.build_manifests`` — per-task ``aido go`` state across phases.
- ``aido.queue_items``     — work queue (claimed via FOR UPDATE SKIP LOCKED).
- ``aido_obs.progress_events`` / ``cli_telemetry`` / ``spend_reports`` — append-only
  streams, BRIN on ts, retention-managed.
- ``aido_obs.run_usage``   — parsed token/usage aggregates from the raw file logs
  (D-5→b: the raw ``logs/*.log`` text stays a file; only aggregates land in PG).

Schema-qualified on Postgres, unqualified on SQLite (tests). BRIN indexes are
Postgres-only.

Revision ID: 0008
Revises: 0007
Create Date: 2026-07-17
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import (
    ensure_schemas,
    has_table,
    is_pg,
    jsonb,
    table_schema,
)

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def _brin(index_name: str, table: str, column: str, schema: str | None) -> None:
    """A BRIN index on Postgres (cheap, ideal for append-only ts), plain b-tree on SQLite."""
    if is_pg():
        op.create_index(index_name, table, [column], schema=schema, postgresql_using="brin")
    else:
        op.create_index(index_name, table, [column], schema=schema)


def upgrade() -> None:
    ensure_schemas()

    # --- aido.run_status — operational run lifecycle (status/registry/pause/hot-config) ---
    s = table_schema("run_status")
    if not has_table("run_status"):
        op.create_table(
            "run_status",
            sa.Column("thread_id", sa.Text(), nullable=False),
            sa.Column("graph_type", sa.Text(), nullable=False),
            sa.Column("query", sa.Text(), server_default=""),
            sa.Column("pid", sa.Integer()),
            sa.Column("status", sa.Text(), nullable=False, server_default="running"),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True)),
            sa.Column("ended_at", sa.DateTime(timezone=True)),
            sa.Column("paused", sa.Boolean(), nullable=False, server_default=sa.text("FALSE")),
            sa.Column("paused_at", sa.DateTime(timezone=True)),
            sa.Column("detail", jsonb(), nullable=False, server_default="{}"),
            sa.Column("hot_config", jsonb(), nullable=False, server_default="{}"),
            sa.PrimaryKeyConstraint("thread_id"),
            sa.CheckConstraint(
                "status IN ('running','completed','failed')", name="ck_run_status_status"
            ),
            schema=s,
        )
        op.create_index("ix_run_status_status", "run_status", ["status"], schema=s)
        op.create_index("ix_run_status_started", "run_status", ["started_at"], schema=s)

    # --- aido.build_manifests — aido go cross-phase state ---
    s = table_schema("build_manifests")
    if not has_table("build_manifests"):
        op.create_table(
            "build_manifests",
            sa.Column("task_id", sa.Text(), nullable=False),
            sa.Column("spec", sa.Text(), nullable=False, server_default=""),
            sa.Column("project_root", sa.Text(), server_default=""),
            sa.Column("base_branch", sa.Text(), server_default="main"),
            sa.Column("status", sa.Text(), nullable=False, server_default="new"),
            sa.Column("pr_url", sa.Text(), server_default=""),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True)),
            sa.Column("phase_outputs", jsonb(), nullable=False, server_default="{}"),
            sa.Column("go_config", jsonb(), nullable=False, server_default="{}"),
            sa.Column("runs", jsonb(), nullable=False, server_default="[]"),
            sa.PrimaryKeyConstraint("task_id"),
            schema=s,
        )

    # --- aido.queue_items — work queue (FOR UPDATE SKIP LOCKED claiming) ---
    s = table_schema("queue_items")
    if not has_table("queue_items"):
        op.create_table(
            "queue_items",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Integer()),
            sa.Column("slug", sa.Text()),
            sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
            sa.Column("spec", jsonb(), nullable=False, server_default="{}"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True)),
            sa.PrimaryKeyConstraint("id"),
            sa.CheckConstraint(
                "status IN ('pending','active','completed')", name="ck_queue_items_status"
            ),
            schema=s,
        )
        op.create_index("ix_queue_items_status", "queue_items", ["status"], schema=s)

    # --- aido_obs append-only streams ---
    s = table_schema("progress_events")
    if not has_table("progress_events"):
        op.create_table(
            "progress_events",
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                autoincrement=True,
                nullable=False,
            ),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("seq", sa.Integer()),
            sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
            sa.Column("event_type", sa.Text()),
            sa.Column("payload", jsonb(), nullable=False, server_default="{}"),
            sa.PrimaryKeyConstraint("id"),
            schema=s,
        )
        op.create_index("ix_progress_events_run", "progress_events", ["run_id"], schema=s)
        _brin("ix_progress_events_ts", "progress_events", "ts", s)

    s = table_schema("cli_telemetry")
    if not has_table("cli_telemetry"):
        op.create_table(
            "cli_telemetry",
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                autoincrement=True,
                nullable=False,
            ),
            sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
            sa.Column("command", sa.Text()),
            sa.Column("backend", sa.Text()),
            sa.Column("model", sa.Text()),
            sa.Column("duration_s", sa.Float()),
            sa.Column("prompt_chars", sa.Integer()),
            sa.Column("detail", jsonb(), nullable=False, server_default="{}"),
            sa.PrimaryKeyConstraint("id"),
            schema=s,
        )
        _brin("ix_cli_telemetry_ts", "cli_telemetry", "ts", s)

    s = table_schema("spend_reports")
    if not has_table("spend_reports"):
        op.create_table(
            "spend_reports",
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                autoincrement=True,
                nullable=False,
            ),
            sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
            sa.Column("provider", sa.Text()),
            sa.Column("amount_usd", sa.Float()),
            sa.Column("detail", jsonb(), nullable=False, server_default="{}"),
            sa.PrimaryKeyConstraint("id"),
            schema=s,
        )
        _brin("ix_spend_reports_ts", "spend_reports", "ts", s)

    # --- aido_obs.run_usage — parsed token/usage aggregates from the raw file logs ---
    s = table_schema("run_usage")
    if not has_table("run_usage"):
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
            schema=s,
        )


def downgrade() -> None:
    for table in (
        "run_usage",
        "spend_reports",
        "cli_telemetry",
        "progress_events",
        "queue_items",
        "build_manifests",
        "run_status",
    ):
        op.drop_table(table, schema=table_schema(table))
