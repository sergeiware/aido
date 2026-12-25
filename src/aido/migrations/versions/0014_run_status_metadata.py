"""Add cumulative pause/resume timing to ``aido.run_status`` (TASK-0 #254).

Revision ID: 0014
Revises: 0013
Create Date: 2026-07-20
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import has_table, jsonb, table_schema

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if not has_table("run_status"):
        return
    op.add_column(
        "run_status",
        sa.Column("run_metadata", jsonb(), nullable=False, server_default="{}"),
        schema=table_schema("run_status"),
    )


def downgrade() -> None:
    if has_table("run_status"):
        op.drop_column("run_status", "run_metadata", schema=table_schema("run_status"))
