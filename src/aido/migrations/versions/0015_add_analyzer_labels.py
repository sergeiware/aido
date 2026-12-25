"""Add the analyzer longitudinal gold-set labels (TASK-0 Phase 4).

``analyzer_labels`` is the calibration gold set itself; no separate calibration
table is created. It lives in the ``analyzer`` domain schema under the same
admin-DSN Alembic ownership as ``analyzer_events``. ``rec_id`` is deliberately an
unconstrained identifier in this revision because its referenced
``analyzer_recommendations`` table belongs to Phase 5; that phase can add the FK
without creating out-of-scope recommendation storage here.

Revision ID: 0015
Revises: 0014
Create Date: 2026-07-20
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, has_table, table_schema

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    ensure_schemas()
    schema = table_schema("analyzer_labels")
    if has_table("analyzer_labels"):
        return
    op.create_table(
        "analyzer_labels",
        sa.Column("label_id", sa.Text(), nullable=False),
        sa.Column("rec_id", sa.Text(), nullable=False),
        sa.Column("rubric", sa.Text(), nullable=False),
        sa.Column("human_verdict", sa.Text(), nullable=False),
        sa.Column("actioned", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("judge_verdict", sa.Text(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("label_id"),
        schema=schema,
    )
    op.create_index("ix_analyzer_labels_rubric", "analyzer_labels", ["rubric"], schema=schema)
    op.create_index("ix_analyzer_labels_rec_id", "analyzer_labels", ["rec_id"], schema=schema)


def downgrade() -> None:
    schema = table_schema("analyzer_labels")
    if not has_table("analyzer_labels"):
        return
    op.drop_index("ix_analyzer_labels_rec_id", table_name="analyzer_labels", schema=schema)
    op.drop_index("ix_analyzer_labels_rubric", table_name="analyzer_labels", schema=schema)
    op.drop_table("analyzer_labels", schema=schema)
