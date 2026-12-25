"""Schema-qualification helpers for the aido Alembic migrations (TASK-0 T-08).

On Postgres each aido table is created in its D-6 domain schema (``aido`` /
``aido_obs`` / ``loop``); on SQLite (no schemas) the schema is ``None`` and the DDL
stays unqualified — so the same migrations run on both dialects. The domain
schemas are provisioned by ``register_domain`` (admin DSN) before Alembic runs;
:func:`ensure_schemas` also creates them defensively so a bare ``alembic upgrade``
on Postgres is self-sufficient.
"""

from __future__ import annotations

from alembic import op

# The distinct Postgres schemas aido tables live in (mirrors substrate_domains).
_PG_SCHEMAS = ("aido", "aido_obs", "loop", "analyzer")

# aido shares the box ``platform`` DB with platform integration's own Alembic chain, so the default
# ``public.alembic_version`` is a collision point (platform integration stamps it; aido then reads a
# foreign revision). Isolate aido's version bookkeeping into aido's own domain schema on
# Postgres. On SQLite (single-chain test DBs, no schemas) keep Alembic's default.
VERSION_SCHEMA = "aido"


def version_table_kwargs(*, is_postgres: bool) -> dict:
    """Alembic ``context.configure`` kwargs that isolate aido's version table.

    Postgres: pin the version table into aido's schema so it never shares
    ``public.alembic_version`` with platform integration. SQLite: return nothing (default).
    """
    if is_postgres:
        return {"version_table": "alembic_version", "version_table_schema": VERSION_SCHEMA}
    return {}


def is_pg() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def jsonb():
    """A JSON column type that renders ``JSONB`` on Postgres, ``JSON`` on SQLite.

    The research-grounded data model (F-02) relies on Postgres ``jsonb`` for the
    detail/tail columns — GIN ``@>`` containment, ``jsonb_path_ops``, expression
    indexes, and the generated-column promotion path. Plain ``sa.JSON()`` compiles
    to ``json`` on Postgres (raw text, not GIN-indexable), so use this variant for
    every flexible/detail column. SQLite keeps ``JSON`` (tests, single-dialect).
    """
    import sqlalchemy as sa
    from sqlalchemy.dialects import postgresql

    return sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def table_schema(table: str) -> str | None:
    """The domain schema for ``table`` on Postgres, else ``None`` (SQLite)."""
    if not is_pg():
        return None
    from aido.substrate_domains import schema_for_table

    return schema_for_table(table)


def fk_target(table: str, col: str) -> str:
    """A ForeignKeyConstraint target, schema-qualified on Postgres."""
    schema = table_schema(table)
    return f"{schema}.{table}.{col}" if schema else f"{table}.{col}"


def ensure_schemas() -> None:
    """Idempotently create the aido domain schemas (Postgres only, no-op on SQLite)."""
    if not is_pg():
        return
    conn = op.get_bind()
    for schema in _PG_SCHEMAS:
        conn.exec_driver_sql(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')


def provision_event_partitions(schema: str, table: str) -> None:
    """Give standalone event tables a default partition for incoming rows."""
    conn = op.get_bind()
    if op.get_context().config.attributes.get("standalone_dsn"):
        conn.exec_driver_sql(
            f'CREATE TABLE "{schema}"."{table}_default" PARTITION OF "{schema}"."{table}" DEFAULT'
        )
        return
    conn.exec_driver_sql(
        "SELECT partman.create_parent("
        f"p_parent_table := '{schema}.{table}', p_control := 'ts', p_interval := '1 month')"
    )


def unregister_monthly_partitions(schema: str, table: str) -> None:
    if not op.get_context().config.attributes.get("standalone_dsn"):
        op.get_bind().exec_driver_sql(
            f"DELETE FROM partman.part_config WHERE parent_table = '{schema}.{table}'"
        )


def has_table(table: str) -> bool:
    """True if ``table`` already exists in its domain schema (dialect-aware)."""
    import sqlalchemy as sa

    inspector = sa.inspect(op.get_bind())
    return inspector.has_table(table, schema=table_schema(table))
