"""Initial schema — all non-FTS tables.

Idempotent: tables are only created if they don't already exist.
FTS tables (experience_fts, tsvector column) are added in revision 0002.

Schema-qualified (TASK-0 T-08): on Postgres each table is created in its D-6
domain schema (aido / aido_obs); on SQLite the schema is None (unqualified).

Revision ID: 0001
Revises: (none)
Create Date: 2026-05-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from aido.migrations._schema import ensure_schemas, fk_target, has_table, table_schema

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    ensure_schemas()

    if not has_table("run_metrics"):
        op.create_table(
            "run_metrics",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("graph_type", sa.Text(), nullable=False),
            sa.Column("depth", sa.Text()),
            sa.Column("mode", sa.Text()),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("total_duration_s", sa.Float()),
            sa.Column("per_node_latency_json", sa.Text()),
            sa.Column("total_input_tokens", sa.Integer()),
            sa.Column("total_output_tokens", sa.Integer()),
            sa.Column("per_node_tokens_json", sa.Text()),
            sa.Column("retry_count", sa.Integer(), server_default=sa.text("0")),
            sa.Column("fallback_triggers", sa.Integer(), server_default=sa.text("0")),
            sa.Column("zero_output_events", sa.Integer(), server_default=sa.text("0")),
            sa.Column("errors_json", sa.Text()),
            sa.Column("source_count", sa.Integer()),
            sa.Column("citation_count", sa.Integer()),
            sa.Column("report_length", sa.Integer()),
            sa.Column("test_pass_rate", sa.Float()),
            sa.Column("loops_completed", sa.Integer()),
            sa.Column("project_root", sa.Text()),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("run_id"),
            schema=table_schema("run_metrics"),
        )
        op.create_index(
            "idx_run_metrics_graph_type",
            "run_metrics",
            ["graph_type"],
            schema=table_schema("run_metrics"),
        )
        op.create_index(
            "idx_run_metrics_created",
            "run_metrics",
            ["created_at"],
            schema=table_schema("run_metrics"),
        )

    if not has_table("improvement_proposals"):
        op.create_table(
            "improvement_proposals",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("graph_type", sa.Text(), nullable=False),
            sa.Column("parameter", sa.Text(), nullable=False),
            sa.Column("current_value", sa.Text(), nullable=False),
            sa.Column("proposed_value", sa.Text(), nullable=False),
            sa.Column("rationale", sa.Text(), nullable=False),
            sa.Column("supporting_metrics_json", sa.Text()),
            sa.Column("severity", sa.Text()),
            sa.Column("risk_tier", sa.Text(), nullable=False),
            sa.Column("status", sa.Text(), server_default=sa.text("'proposed'")),
            sa.Column("applied_at", sa.DateTime()),
            sa.Column("outcome_metrics_json", sa.Text()),
            sa.Column("regression_detected", sa.Boolean(), server_default=sa.text("FALSE")),
            sa.ForeignKeyConstraint(["run_id"], [fk_target("run_metrics", "run_id")]),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("improvement_proposals"),
        )
        op.create_index(
            "idx_proposals_parameter",
            "improvement_proposals",
            ["parameter"],
            schema=table_schema("improvement_proposals"),
        )
        op.create_index(
            "idx_proposals_status",
            "improvement_proposals",
            ["status"],
            schema=table_schema("improvement_proposals"),
        )

    if not has_table("circuit_breaker"):
        op.create_table(
            "circuit_breaker",
            sa.Column("parameter", sa.Text(), nullable=False),
            sa.Column("frozen_at", sa.DateTime()),
            sa.Column("reason", sa.Text()),
            sa.Column("regression_run_id", sa.Text()),
            sa.PrimaryKeyConstraint("parameter"),
            schema=table_schema("circuit_breaker"),
        )

    if not has_table("experience_bank"):
        op.create_table(
            "experience_bank",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("graph_type", sa.Text(), nullable=False),
            sa.Column("query_type", sa.Text()),
            sa.Column("query_summary", sa.Text()),
            sa.Column("depth", sa.Text(), nullable=False),
            sa.Column("mode", sa.Text(), nullable=False),
            sa.Column("model_chain_json", sa.Text()),
            sa.Column("quality_score", sa.Float()),
            sa.Column("source_count", sa.Integer()),
            sa.Column("total_duration_s", sa.Float()),
            sa.Column("total_tokens", sa.Integer()),
            sa.Column("success", sa.Boolean(), nullable=False),
            sa.Column("retrieval_strength", sa.Float(), server_default=sa.text("1.0")),
            sa.Column("last_accessed", sa.DateTime()),
            sa.Column("project_version", sa.Text()),
            sa.Column("toolchain_version", sa.Text()),
            sa.ForeignKeyConstraint(["run_id"], [fk_target("run_metrics", "run_id")]),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("experience_bank"),
        )
        op.create_index(
            "idx_experience_graph_type",
            "experience_bank",
            ["graph_type"],
            schema=table_schema("experience_bank"),
        )

    if not has_table("reflection_audit_log"):
        op.create_table(
            "reflection_audit_log",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("graph_type", sa.Text(), nullable=False),
            sa.Column("action", sa.Text(), nullable=False),
            sa.Column("level", sa.Text(), nullable=False),
            sa.Column("node_name", sa.Text()),
            sa.Column("parameter", sa.Text()),
            sa.Column("old_value", sa.Text()),
            sa.Column("new_value", sa.Text()),
            sa.Column("rationale", sa.Text()),
            sa.Column("approval_mode", sa.Text()),
            sa.Column("approval_status", sa.Text(), server_default=sa.text("'pending'")),
            sa.Column("approved_by", sa.Text()),
            sa.Column("approved_at", sa.DateTime()),
            sa.Column("outcome", sa.Text()),
            sa.Column("outcome_measured_at", sa.DateTime()),
            sa.ForeignKeyConstraint(["run_id"], [fk_target("run_metrics", "run_id")]),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("reflection_audit_log"),
        )
        s = table_schema("reflection_audit_log")
        op.create_index("idx_audit_run_id", "reflection_audit_log", ["run_id"], schema=s)
        op.create_index("idx_audit_action", "reflection_audit_log", ["action"], schema=s)
        op.create_index("idx_audit_status", "reflection_audit_log", ["approval_status"], schema=s)
        op.create_index("idx_audit_created", "reflection_audit_log", ["created_at"], schema=s)

    if not has_table("prompt_feedback"):
        op.create_table(
            "prompt_feedback",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Text()),
            sa.Column("line_start", sa.Integer()),
            sa.Column("line_end", sa.Integer()),
            sa.Column("comment", sa.Text()),
            sa.Column("edited_text", sa.Text()),
            sa.Column("status", sa.Text(), server_default=sa.text("'pending'")),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("addressed_at", sa.DateTime()),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("prompt_feedback"),
        )
        s = table_schema("prompt_feedback")
        op.create_index("idx_prompt_feedback_status", "prompt_feedback", ["status"], schema=s)
        op.create_index("idx_prompt_feedback_run_id", "prompt_feedback", ["run_id"], schema=s)

    if not has_table("doc_feedback"):
        op.create_table(
            "doc_feedback",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("doc_path", sa.Text(), nullable=False),
            sa.Column("line_start", sa.Integer()),
            sa.Column("line_end", sa.Integer()),
            sa.Column("comment", sa.Text()),
            sa.Column("edited_text", sa.Text()),
            sa.Column("status", sa.Text(), server_default=sa.text("'pending'")),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("addressed_at", sa.DateTime()),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("doc_feedback"),
        )
        s = table_schema("doc_feedback")
        op.create_index("idx_doc_feedback_status", "doc_feedback", ["status"], schema=s)
        op.create_index("idx_doc_feedback_doc_path", "doc_feedback", ["doc_path"], schema=s)

    if not has_table("doc_suggestions"):
        op.create_table(
            "doc_suggestions",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("doc_path", sa.Text(), nullable=False),
            sa.Column("original_text", sa.Text(), nullable=False),
            sa.Column("suggested_text", sa.Text(), nullable=False),
            sa.Column("char_start", sa.Integer(), nullable=False),
            sa.Column("char_end", sa.Integer(), nullable=False),
            sa.Column("context_before", sa.Text()),
            sa.Column("context_after", sa.Text()),
            sa.Column("status", sa.Text(), server_default=sa.text("'pending'")),
            sa.Column("created_at", sa.DateTime(), server_default=sa.text("CURRENT_TIMESTAMP")),
            sa.Column("resolved_at", sa.DateTime()),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("doc_suggestions"),
        )
        s = table_schema("doc_suggestions")
        op.create_index("idx_doc_suggestions_status", "doc_suggestions", ["status"], schema=s)
        op.create_index("idx_doc_suggestions_doc_path", "doc_suggestions", ["doc_path"], schema=s)

    # Usage tables (runs + token_events) — aido_obs schema on Postgres.
    if not has_table("runs"):
        op.create_table(
            "runs",
            sa.Column("run_id", sa.Text(), nullable=False),
            sa.Column("started_at", sa.Float()),
            sa.Column("completed_at", sa.Float()),
            sa.Column("prompt", sa.Text()),
            sa.Column("depth", sa.Text()),
            sa.Column("backend", sa.Text()),
            sa.Column("jira_key", sa.Text()),
            sa.Column("report_path", sa.Text()),
            sa.Column("total_input_tokens", sa.Integer()),
            sa.Column("total_output_tokens", sa.Integer()),
            sa.Column("cache_read_tokens", sa.Integer()),
            sa.Column("cache_creation_tokens", sa.Integer()),
            sa.Column("cost_usd", sa.Float()),
            sa.Column("recorded_at", sa.Float()),
            sa.Column("project_root", sa.Text()),
            sa.PrimaryKeyConstraint("run_id"),
            schema=table_schema("runs"),
        )

    if not has_table("token_events"):
        op.create_table(
            "token_events",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("run_id", sa.Text()),
            sa.Column("node", sa.Text()),
            sa.Column("model", sa.Text()),
            sa.Column("input_tokens", sa.Integer()),
            sa.Column("output_tokens", sa.Integer()),
            sa.Column("cache_read_tokens", sa.Integer()),
            sa.Column("cache_creation_tokens", sa.Integer()),
            sa.Column("cost_usd", sa.Float()),
            sa.Column("recorded_at", sa.Float()),
            sa.ForeignKeyConstraint(["run_id"], [fk_target("runs", "run_id")]),
            sa.PrimaryKeyConstraint("id"),
            schema=table_schema("token_events"),
        )


def downgrade() -> None:
    op.drop_table("token_events", schema=table_schema("token_events"))
    op.drop_table("runs", schema=table_schema("runs"))
    op.drop_table("doc_suggestions", schema=table_schema("doc_suggestions"))
    op.drop_table("doc_feedback", schema=table_schema("doc_feedback"))
    op.drop_table("prompt_feedback", schema=table_schema("prompt_feedback"))
    op.drop_table("reflection_audit_log", schema=table_schema("reflection_audit_log"))
    op.drop_table("experience_bank", schema=table_schema("experience_bank"))
    op.drop_table("circuit_breaker", schema=table_schema("circuit_breaker"))
    op.drop_table("improvement_proposals", schema=table_schema("improvement_proposals"))
    op.drop_table("run_metrics", schema=table_schema("run_metrics"))
