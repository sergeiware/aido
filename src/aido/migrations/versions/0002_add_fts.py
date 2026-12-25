"""Add FTS to experience_bank.

SQLite: FTS5 virtual table + three triggers (ai, ad, au).
Postgres: tsvector generated column + GIN index.

Revision ID: 0002
Revises: 0001
Create Date: 2026-05-25
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    conn = op.get_bind()
    dialect = conn.dialect.name

    if dialect == "sqlite":
        # FTS5 virtual table for experience bank search
        op.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS experience_fts USING fts5(
                query_summary,
                content='experience_bank',
                content_rowid='id'
            )
        """)
        op.execute("""
            CREATE TRIGGER IF NOT EXISTS experience_ai AFTER INSERT ON experience_bank BEGIN
                INSERT INTO experience_fts(rowid, query_summary) VALUES (new.id, new.query_summary);
            END
        """)
        op.execute("""
            CREATE TRIGGER IF NOT EXISTS experience_ad AFTER DELETE ON experience_bank BEGIN
                INSERT INTO experience_fts(experience_fts, rowid, query_summary)
                    VALUES ('delete', old.id, old.query_summary);
            END
        """)
        op.execute("""
            CREATE TRIGGER IF NOT EXISTS experience_au AFTER UPDATE ON experience_bank BEGIN
                INSERT INTO experience_fts(experience_fts, rowid, query_summary)
                    VALUES ('delete', old.id, old.query_summary);
                INSERT INTO experience_fts(rowid, query_summary) VALUES (new.id, new.query_summary);
            END
        """)
    elif dialect == "postgresql":
        # tsvector generated column for experience bank FTS (schema-qualified, T-08)
        from aido.migrations._schema import table_schema

        eb = f'"{table_schema("experience_bank")}".experience_bank'
        op.execute(f"""
            ALTER TABLE {eb}
            ADD COLUMN IF NOT EXISTS query_summary_tsv tsvector
                GENERATED ALWAYS AS (to_tsvector('english', coalesce(query_summary, ''))) STORED
        """)
        op.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_experience_fts_gin
            ON {eb} USING GIN (query_summary_tsv)
        """)


def downgrade() -> None:
    conn = op.get_bind()
    dialect = conn.dialect.name

    if dialect == "sqlite":
        op.execute("DROP TRIGGER IF EXISTS experience_au")
        op.execute("DROP TRIGGER IF EXISTS experience_ad")
        op.execute("DROP TRIGGER IF EXISTS experience_ai")
        op.execute("DROP TABLE IF EXISTS experience_fts")
    elif dialect == "postgresql":
        from aido.migrations._schema import table_schema

        schema = table_schema("experience_bank")
        op.execute(f'DROP INDEX IF EXISTS "{schema}".idx_experience_fts_gin')
        op.execute(
            f'ALTER TABLE "{schema}".experience_bank DROP COLUMN IF EXISTS query_summary_tsv'
        )
