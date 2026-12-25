"""Add the durable nightly analyzer watermark (TASK-0 Phase 6).

The row records only the last fully persisted cross-run batch point.  Findings,
recommendations, and its watermark are written through one relational transaction so
a failed batch is retried from the prior successful point.

Revision ID: 0018
Revises: 0017
Create Date: 2026-07-27
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, has_table, table_schema

revision = "0018"
down_revision = "0017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Create the single-row-per-job watermark relation."""
    ensure_schemas()
    if has_table("analyzer_batch_state"):
        return
    op.create_table(
        "analyzer_batch_state",
        sa.Column("job_name", sa.Text(), nullable=False),
        sa.Column("watermark_finished_at", sa.DateTime(timezone=True)),
        sa.Column("watermark_run_id", sa.Text()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("job_name"),
        schema=table_schema("analyzer_batch_state"),
    )


def downgrade() -> None:
    """Remove the Phase-6-only watermark relation."""
    if has_table("analyzer_batch_state"):
        op.drop_table("analyzer_batch_state", schema=table_schema("analyzer_batch_state"))
