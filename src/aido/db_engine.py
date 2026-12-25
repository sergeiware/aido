"""Shared SQLAlchemy engine for aido.

Single engine singleton used by reflection_db, usage_db, and Alembic migrations.

**DSN resolution (two DSNs, admin/app role split).** aido runs
on the platform integration substrate Postgres via two roles, so there are two resolvers:

- :func:`resolve_app_url` — the **runtime DML** DSN (app role). Precedence:
  ``AIDO_DB_DSN`` (explicit local-dev override) → ``AIDO_PLATFORM_DATABASE_URL`` (primary —
  the substrate app role) → ``AIDO_TEST_DB_URL`` (the test-harness-only SQLite opt-in;
  never set in production). **Postgres-only (T-04): raises if none resolves — there is
  no silent SQLite fallback.** All *runtime* readers/writers use this via
  :func:`get_engine`.
- :func:`resolve_admin_url` — the **DDL/migration** DSN (admin role). Precedence:
  ``AIDO_PLATFORM_ADMIN_DATABASE_URL`` (primary — needed for ``CREATE SCHEMA`` /
  ``register_domain`` / Alembic, which the app role's ``REVOKE CREATE`` forbids)
  → falls back to the app URL only for single-role test DBs. Alembic's
  ``migrations/env`` uses this, never the runtime resolver.

An optional ``AIDO_DB_SCHEMA`` sets the connection ``search_path`` so unqualified
DML targets the domain schema.
"""

from __future__ import annotations

import logging
import os

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine

from aido.optional_deps import platform_env, platform_env_name

_engine: Engine | None = None
logger = logging.getLogger(__name__)


class SubstrateDSNMissing(RuntimeError):
    """Raised when no substrate DSN resolves — aido is Postgres-only (T-04, no fallback)."""


def resolve_app_url() -> str:
    """The runtime app-role DSN: AIDO_DB_DSN override → AIDO_PLATFORM_DATABASE_URL → test-only.

    ``AIDO_DB_DSN`` is an explicit local-dev override (it wins when set, so a developer
    can point aido at a throwaway Postgres); otherwise the substrate app DSN
    ``AIDO_PLATFORM_DATABASE_URL`` is primary. ``AIDO_TEST_DB_URL`` is a **test-harness-only**
    lowest-precedence SQLite opt-in (set by conftest, never in production).

    Postgres-only (TASK-0 T-04): raises :class:`SubstrateDSNMissing` when nothing
    resolves — there is no silent ``~/.aido/reflection.db`` SQLite fallback anymore, so a
    misconfigured runtime fails fast with an actionable error instead of silently writing
    to a throwaway local file.
    """
    override = os.environ.get("AIDO_DB_DSN")
    substrate_url = platform_env("DATABASE_URL")
    if override and substrate_url and override != substrate_url:
        logger.warning(
            "AIDO_DB_DSN overrides %s; aido is using the local-dev target",
            platform_env_name("DATABASE_URL"),
        )
    url = override or substrate_url or os.environ.get("AIDO_TEST_DB_URL")
    if not url:
        raise SubstrateDSNMissing(
            f"No substrate DSN resolvable. Set {platform_env_name('DATABASE_URL')} (the substrate "
            "app role) — or AIDO_DB_DSN for a local override. aido is Postgres-only "
            "(TASK-0 T-04); the SQLite fallback was removed."
        )
    return url


def resolve_admin_url() -> str:
    """The DDL/migration admin-role DSN: AIDO_PLATFORM_ADMIN_DATABASE_URL → app URL.

    Mirrors platform integration's ``resolve_migration_url()``. The admin DSN is required for
    ``CREATE SCHEMA`` / ``register_domain`` / ``alembic upgrade`` because the
    least-privilege app role has no ``CREATE`` privilege. Falls back to the app URL
    for single-role test databases where one role owns everything.
    """
    return platform_env("ADMIN_DATABASE_URL") or resolve_app_url()


def db_schema() -> str | None:
    """The optional domain schema to pin on the connection ``search_path``."""
    return os.environ.get("AIDO_DB_SCHEMA") or None


def _apply_search_path(engine: Engine, schema: str) -> None:
    """Set ``search_path`` to ``schema,public`` on every Postgres connection."""

    @event.listens_for(engine, "connect")
    def _set_search_path(dbapi_conn, _rec):  # pragma: no cover - trivial callback
        with dbapi_conn.cursor() as cur:
            cur.execute(f'SET search_path TO "{schema}", public')


def _db_url() -> str:
    """Back-compat alias for the runtime app-role resolver (pre-T-07 callers)."""
    return resolve_app_url()


def get_engine() -> Engine:
    """Return the shared runtime (app-role) engine singleton, creating it on first call."""
    global _engine
    if _engine is not None:
        return _engine
    url = resolve_app_url()
    if url.startswith("sqlite:///"):
        path = url[len("sqlite:///") :]
        os.makedirs(os.path.dirname(path), exist_ok=True)
    _engine = create_engine(url)
    schema = db_schema()
    if schema and not url.startswith("sqlite:///"):
        _apply_search_path(_engine, schema)
    ensure_runtime_schema(_engine)
    return _engine


def ensure_runtime_schema(engine: Engine) -> None:
    """Lazily create the aido schema at runtime — SQLite (local/test) only.

    On Postgres the schema is provisioned out-of-band under the ADMIN DSN
    (``register_domain`` + Alembic at bootstrap — AD-1(b), TASK-0), because the
    least-privilege app role has no ``CREATE`` privilege. So at runtime this is a
    no-op on Postgres and a full Alembic ``init_schema`` on SQLite, where there is
    no admin/app split and no separate bootstrap step.
    """
    if engine.dialect.name == "sqlite":
        init_schema(engine)


def init_schema(engine: Engine) -> None:
    """Create/upgrade every aido-owned table via Alembic against ``engine``.

    The single schema-creation path (TASK-0 T-09 — Alembic single owner). Runs
    ``alembic upgrade head`` with an injected connection so every aido table —
    reflection, usage, and ``loop_*`` — is owned by Alembic on both SQLite (tests)
    and Postgres (the substrate). Replaces the per-module raw ``CREATE TABLE`` DDL
    (``reflection_db._ensure_schema`` / ``usage_db._ensure_usage_schema`` /
    ``run_trace.ensure_schema``). Idempotent — safe to call repeatedly.

    A bare ``Config`` (no ``alembic.ini``) is used so ``migrations/env`` skips
    ``fileConfig`` and does not churn global logging on every call.
    """
    from alembic import command
    from alembic.config import Config

    migrations_dir = os.path.join(os.path.dirname(__file__), "migrations")
    cfg = Config()
    cfg.set_main_option("script_location", migrations_dir)
    with engine.connect() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")


def reset_engine() -> None:
    """Dispose and reset the engine singleton (for testing)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None
