"""Add project_root column to experience_bank.

Revision ID: 0003
Revises: 0002
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import table_schema

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    schema = table_schema("experience_bank")  # None on SQLite, "aido" on Postgres
    cols = (
        {row[1] for row in conn.execute(sa.text("PRAGMA table_info(experience_bank)"))}
        if conn.dialect.name == "sqlite"
        else {
            row[0]
            for row in conn.execute(
                sa.text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'experience_bank' AND table_schema = :schema"
                ),
                {"schema": schema},
            )
        }
    )
    if "project_root" not in cols:
        op.add_column("experience_bank", sa.Column("project_root", sa.Text()), schema=schema)


def downgrade() -> None:
    conn = op.get_bind()
    if conn.dialect.name != "sqlite":
        op.drop_column("experience_bank", "project_root", schema=table_schema("experience_bank"))
    # SQLite: no-op (ALTER TABLE DROP COLUMN requires SQLite 3.35+; skip for compat)
