"""Add analyzer themes and cross-cutting recommendation labels (TASK-0 Phase 5).

Themes are optional adjacency parents for similar-but-distinct recommendation
clusters.  This revision creates the theme and many-to-many tag tables, then adds
the deferred ``analyzer_recommendations.theme_id`` foreign key now that its target
exists.  The foreign-key alteration is Postgres-only because SQLite cannot add a
constraint to an existing table without rebuilding it.

Revision ID: 0017
Revises: 0016
Create Date: 2026-07-20
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, fk_target, has_table, is_pg, table_schema

revision = "0017"
down_revision = "0016"
branch_labels = None
depends_on = None

_THEME_FK = "analyzer_recommendations_theme_id_fkey"


def upgrade() -> None:
    ensure_schemas()
    schema = table_schema("analyzer_themes")
    if not has_table("analyzer_themes"):
        op.create_table(
            "analyzer_themes",
            sa.Column("theme_id", sa.Text(), nullable=False),
            sa.Column("title", sa.Text(), nullable=False),
            sa.Column("description", sa.Text(), nullable=False),
            sa.Column(
                "origin",
                sa.Enum(
                    "auto_suggested",
                    "human_created",
                    name="analyzer_theme_origin",
                    schema=schema,
                ),
                nullable=False,
            ),
            sa.Column("bd_epic_ref", sa.Text()),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.PrimaryKeyConstraint("theme_id"),
            schema=schema,
        )
    if not has_table("analyzer_recommendation_labels"):
        op.create_table(
            "analyzer_recommendation_labels",
            sa.Column("rec_id", sa.Text(), nullable=False),
            sa.Column("label", sa.Text(), nullable=False),
            sa.ForeignKeyConstraint(["rec_id"], [fk_target("analyzer_recommendations", "rec_id")]),
            sa.PrimaryKeyConstraint("rec_id", "label"),
            schema=schema,
        )
    if is_pg():
        op.create_foreign_key(
            _THEME_FK,
            "analyzer_recommendations",
            "analyzer_themes",
            ["theme_id"],
            ["theme_id"],
            source_schema=table_schema("analyzer_recommendations"),
            referent_schema=schema,
        )


def downgrade() -> None:
    schema = table_schema("analyzer_themes")
    if is_pg() and has_table("analyzer_recommendations"):
        op.drop_constraint(
            _THEME_FK,
            "analyzer_recommendations",
            type_="foreignkey",
            schema=table_schema("analyzer_recommendations"),
        )
    if has_table("analyzer_recommendation_labels"):
        op.drop_table("analyzer_recommendation_labels", schema=schema)
    if has_table("analyzer_themes"):
        op.drop_table("analyzer_themes", schema=schema)
