"""Add research_prompts table.

Revision ID: 0004
Revises: 0003
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import table_schema

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    s = table_schema("research_prompts")
    op.create_table(
        "research_prompts",
        sa.Column("id", sa.String(), nullable=False),
        sa.Column("registry_id", sa.String(), nullable=False),
        sa.Column("project", sa.String(), nullable=False),
        sa.Column("doc_path", sa.String(), nullable=True),
        sa.Column("model", sa.String(), nullable=True),
        sa.Column("prompt_text", sa.Text(), nullable=True),
        sa.Column("run_date", sa.DateTime(timezone=True), nullable=True),
        sa.Column("config", sa.JSON(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(), nullable=False, server_default="complete"),
        sa.Column("query", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        schema=s,
    )
    op.create_index("ix_research_prompts_project", "research_prompts", ["project"], schema=s)
    op.create_index("ix_research_prompts_created_at", "research_prompts", ["created_at"], schema=s)


def downgrade() -> None:
    s = table_schema("research_prompts")
    op.drop_index("ix_research_prompts_created_at", "research_prompts", schema=s)
    op.drop_index("ix_research_prompts_project", "research_prompts", schema=s)
    op.drop_table("research_prompts", schema=s)
