"""Add analyzer findings and recommendation clusters (TASK-0 Phase 5).

Raw findings are append-only occurrence evidence.  Recommendations are their
human-facing, exact-fingerprint clusters; the nullable finding FK makes a bad
cluster reversible without deleting an occurrence.  The tables are provisioned
by aido's admin-DSN Alembic chain in the ``analyzer`` schema.

Revision ID: 0016
Revises: 0015
Create Date: 2026-07-20
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, fk_target, has_table, jsonb, table_schema

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    ensure_schemas()
    schema = table_schema("analyzer_recommendations")
    recommendations_exist = has_table("analyzer_recommendations")
    findings_exist = has_table("analyzer_findings")
    if recommendations_exist and findings_exist:
        return
    if recommendations_exist or findings_exist:
        raise RuntimeError("analyzer finding/recommendation tables must be created together")

    op.create_table(
        "analyzer_recommendations",
        sa.Column("rec_id", sa.Text(), nullable=False),
        sa.Column(
            "recommendation_type",
            sa.Enum(
                "enhancement",
                "divergence_framework",
                name="analyzer_recommendation_type",
                schema=schema,
            ),
            nullable=False,
        ),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column(
            "severity",
            sa.Enum(
                "must_fix",
                "worth_considering",
                "advisory",
                name="analyzer_recommendation_severity",
                schema=schema,
            ),
            nullable=False,
        ),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("priority_score", sa.Float()),
        sa.Column("fingerprint_sig", sa.Text(), nullable=False),
        sa.Column("occurrence_count", sa.Integer(), nullable=False),
        sa.Column("corroborated", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("rubric", sa.Text(), nullable=False),
        sa.Column(
            "triage_state",
            sa.Enum(
                "new",
                "triage",
                "accepted",
                "rejected",
                "edited",
                "promoted",
                "archived_noise",
                "superseded",
                name="analyzer_triage_state",
                schema=schema,
            ),
            nullable=False,
        ),
        sa.Column("bd_ref", sa.Text()),
        # analyzer_themes is deliberately introduced by the follow-up hierarchy slice.
        sa.Column("theme_id", sa.Text()),
        sa.Column(
            "parent_id", sa.Text(), sa.ForeignKey(fk_target("analyzer_recommendations", "rec_id"))
        ),
        sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("rec_id"),
        schema=schema,
    )
    op.create_index(
        "ix_analyzer_recommendations_fingerprint_sig",
        "analyzer_recommendations",
        ["fingerprint_sig"],
        schema=schema,
    )
    op.create_index(
        "ix_analyzer_recommendations_triage_priority",
        "analyzer_recommendations",
        ["triage_state", "priority_score"],
        schema=schema,
    )

    op.create_table(
        "analyzer_findings",
        sa.Column("finding_id", sa.Text(), nullable=False),
        sa.Column("sweep_id", sa.Text(), nullable=False),
        sa.Column("run_id", sa.Text()),
        sa.Column("doc_id", sa.Text()),
        sa.Column(
            "tier",
            sa.Enum(
                "deterministic",
                "generative",
                name="analyzer_finding_tier",
                schema=schema,
            ),
            nullable=False,
        ),
        sa.Column(
            "raw_severity",
            sa.Enum(
                "must_fix",
                "worth_considering",
                "advisory",
                name="analyzer_finding_severity",
                schema=schema,
            ),
            nullable=False,
        ),
        sa.Column("raw_confidence", sa.Float(), nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column("evidence", jsonb(), nullable=False),
        sa.Column(
            "recommendation_id",
            sa.Text(),
            sa.ForeignKey(fk_target("analyzer_recommendations", "rec_id")),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("finding_id"),
        schema=schema,
    )
    op.create_index(
        "ix_analyzer_findings_sweep_id", "analyzer_findings", ["sweep_id"], schema=schema
    )
    op.create_index(
        "ix_analyzer_findings_recommendation_id",
        "analyzer_findings",
        ["recommendation_id"],
        schema=schema,
    )
    op.create_index(
        "ix_analyzer_findings_fingerprint", "analyzer_findings", ["fingerprint"], schema=schema
    )


def downgrade() -> None:
    schema = table_schema("analyzer_recommendations")
    if not has_table("analyzer_recommendations"):
        return
    if has_table("analyzer_findings"):
        op.drop_index(
            "ix_analyzer_findings_fingerprint", table_name="analyzer_findings", schema=schema
        )
        op.drop_index(
            "ix_analyzer_findings_recommendation_id", table_name="analyzer_findings", schema=schema
        )
        op.drop_index(
            "ix_analyzer_findings_sweep_id", table_name="analyzer_findings", schema=schema
        )
        op.drop_table("analyzer_findings", schema=schema)
    op.drop_index(
        "ix_analyzer_recommendations_triage_priority",
        table_name="analyzer_recommendations",
        schema=schema,
    )
    op.drop_index(
        "ix_analyzer_recommendations_fingerprint_sig",
        table_name="analyzer_recommendations",
        schema=schema,
    )
    op.drop_table("analyzer_recommendations", schema=schema)
