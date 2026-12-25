"""TASK-0 T-04 — aido is Postgres-only; the SQLite fallback is removed.

The runtime resolver fails fast when no substrate DSN resolves, instead of silently
writing to a throwaway ``~/.aido/reflection.db``. (The test harness keeps an *explicit*
SQLite opt-in via ``AIDO_TEST_DB_URL`` — set by conftest — which these tests strip to
exercise the production fail-fast path.)
"""

from __future__ import annotations

import pytest

from aido import db_engine


def test_no_sqlite_fallback_helper_remains():
    # The silent fallback function is gone (was _sqlite_fallback_url).
    assert not hasattr(db_engine, "_sqlite_fallback_url")


def test_resolve_app_url_fails_fast_without_dsn(monkeypatch):
    for var in ("AIDO_DB_DSN", "AIDO_PLATFORM_DATABASE_URL", "AIDO_TEST_DB_URL"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(db_engine.SubstrateDSNMissing) as exc:
        db_engine.resolve_app_url()
    # actionable: names the expected env var
    assert "AIDO_PLATFORM_DATABASE_URL" in str(exc.value)


def test_get_engine_fails_fast_without_dsn(monkeypatch):
    for var in ("AIDO_DB_DSN", "AIDO_PLATFORM_DATABASE_URL", "AIDO_TEST_DB_URL"):
        monkeypatch.delenv(var, raising=False)
    db_engine.reset_engine()
    with pytest.raises(db_engine.SubstrateDSNMissing):
        db_engine.get_engine()


def test_explicit_postgres_dsn_is_used_verbatim(monkeypatch):
    monkeypatch.delenv("AIDO_TEST_DB_URL", raising=False)
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    assert db_engine.resolve_app_url() == "postgresql://app@host/platform"
