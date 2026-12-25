"""Alembic migration environment — dual-dialect (Postgres + SQLite)."""

from __future__ import annotations

import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = None

# TASK-0: aido shares the box ``platform`` DB with platform integration's OWN Alembic chain, so the
# default ``public.alembic_version`` collides (platform integration stamps it; aido reads a foreign
# rev). ``_schema.version_table_kwargs`` isolates aido's version table into aido's schema
# on Postgres. Kept in _schema (importable) so it is unit-testable without a live context.
from aido.migrations._schema import VERSION_SCHEMA, version_table_kwargs


def _ensure_version_schema(engine) -> None:
    """Alembic never creates ``version_table_schema`` itself, so a bare ``upgrade`` on
    a fresh Postgres would fail before any migration runs. Create it defensively on its
    OWN committed connection — never on the connection Alembic is about to migrate: an
    uncommitted ``CREATE SCHEMA`` there opens a transaction that nests Alembic's own, so
    the whole run (schema, version table, every migration) rolls back on connection close
    while Alembic still logs success. No-op on SQLite (no schemas)."""
    if engine.dialect.name != "postgresql":
        return
    from sqlalchemy import text

    with engine.begin() as conn:  # engine.begin() commits on exit — isolated from Alembic
        conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{VERSION_SCHEMA}"'))


def _get_url() -> str:
    # TASK-0 T-07 / AD-1(b): Alembic runs DDL, so it resolves the ADMIN DSN
    # (AIDO_PLATFORM_ADMIN_DATABASE_URL) — the app role has no CREATE. resolve_admin_url
    # falls back to the app URL (and its SQLite fallback) for single-role/test DBs.
    from aido.db_engine import resolve_admin_url

    url = config.attributes.get("standalone_dsn") or resolve_admin_url()
    if url.startswith("sqlite:///"):
        os.makedirs(os.path.dirname(url[len("sqlite:///") :]), exist_ok=True)
    return url


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url") or _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        **version_table_kwargs(is_postgres=url.startswith("postgresql")),
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    # Support an injected connection (from aido db migrate or tests)
    injected = config.attributes.get("connection")
    if injected is not None:
        # Injected connections (tests / init_schema) own their own transaction, and on
        # Postgres the aido schema is already provisioned by register_domain — so do NOT
        # create it here (a manual DDL execute would nest/roll back the caller's tx).
        context.configure(
            connection=injected,
            target_metadata=target_metadata,
            **version_table_kwargs(is_postgres=injected.dialect.name == "postgresql"),
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    url = _get_url()
    engine = create_engine(url)
    _ensure_version_schema(engine)  # separate committed tx, before Alembic's connection
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            **version_table_kwargs(is_postgres=connection.dialect.name == "postgresql"),
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
