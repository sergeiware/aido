"""TASK-0 cutover regression — aido's Alembic version table must not collide with
platform integration's on the shared box ``platform`` DB.

The bug: aido shares one Postgres DB with platform integration, whose own Alembic chain stamps
``public.alembic_version`` (e.g. rev 0017). aido's ``context.configure`` used the
default version table, so aido's ``upgrade head`` read platform integration's foreign revision and
died with ``Can't locate revision identified by '0017'``. The fix pins aido's version
table into aido's own schema on Postgres. This never surfaced in the SQLite test suite
because SQLite has no platform integration chain and no schemas — the exact Postgres-path gap.
"""

from __future__ import annotations

from aido.migrations._schema import VERSION_SCHEMA, version_table_kwargs


def test_postgres_isolates_version_table_into_aido_schema():
    kwargs = version_table_kwargs(is_postgres=True)
    # Pinned into aido's schema, away from platform integration's public.alembic_version.
    assert kwargs["version_table_schema"] == VERSION_SCHEMA == "aido"
    assert kwargs["version_table"] == "alembic_version"


def test_sqlite_keeps_alembic_default():
    # SQLite has no schemas and no competing chain — never pin a schema (would error).
    assert version_table_kwargs(is_postgres=False) == {}
