"""Drop the run_metrics FKs on the reflection tables (TASK-0 T-05 / #253).

The legacy ``~/.aido/reflection.db`` has real child rows — experience_bank (14),
improvement_proposals (63), reflection_audit_log (63) — whose ``run_id`` references
a ``run_metrics`` row that was never written (run_metrics is empty). These records
are self-contained; the FK to run_metrics is stricter than reality and would reject
all 140 rows at migration. Remove the three ``run_metrics`` foreign keys so the historical reflection data
migrates cleanly and future writes aren't gated on a run_metrics parent.

Postgres-only: SQLite cannot ``ALTER TABLE DROP CONSTRAINT`` without a full table
rebuild, and the SQLite path retires at T-04 — so this is a no-op on SQLite.

Revision ID: 0007
Revises: 0006
Create Date: 2026-07-17
"""

from __future__ import annotations

from alembic import op

from aido.migrations._schema import is_pg, table_schema

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# table -> its Postgres-convention FK name (``<table>_run_id_fkey``), verified on the box.
_FK_TABLES = ("experience_bank", "improvement_proposals", "reflection_audit_log")


def upgrade() -> None:
    if not is_pg():
        return  # SQLite: no-op (can't drop a constraint in place; retires at T-04)
    for table in _FK_TABLES:
        op.drop_constraint(
            f"{table}_run_id_fkey", table, type_="foreignkey", schema=table_schema(table)
        )


def downgrade() -> None:
    if not is_pg():
        return
    for table in _FK_TABLES:
        op.create_foreign_key(
            f"{table}_run_id_fkey",
            table,
            "run_metrics",
            ["run_id"],
            ["run_id"],
            source_schema=table_schema(table),
            referent_schema=table_schema("run_metrics"),
        )
