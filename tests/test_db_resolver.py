"""TASK-0 T-07 — the two-DSN (app / admin) resolver.

Verifies db_engine.resolve_app_url / resolve_admin_url / db_schema precedence and
that migrations resolve the admin DSN while runtime resolves the app DSN (AD-1(b) /
admin-DML role split). The autouse ``_aido_db_env_isolation`` conftest fixture
strips all DB-routing env vars first, so each test starts from a clean slate.
"""

from __future__ import annotations

from aido import db_engine


def test_resolve_app_url_prefers_platform_database_url(monkeypatch):
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    assert db_engine.resolve_app_url() == "postgresql://app@host/platform"


def test_resolvers_follow_platform_env_prefix_at_call_time(tmp_path, monkeypatch):
    config = tmp_path / ".aido" / "config.yaml"
    config.parent.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/default")
    monkeypatch.setenv("EXAMPLE_PLATFORM_DATABASE_URL", "postgresql://app@host/configured")
    monkeypatch.setenv("EXAMPLE_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/configured")

    assert db_engine.resolve_app_url() == "postgresql://app@host/default"

    config.write_text("platform:\n  env_prefix: EXAMPLE_PLATFORM\n", encoding="utf-8")
    assert db_engine.resolve_app_url() == "postgresql://app@host/configured"
    assert db_engine.resolve_admin_url() == "postgresql://admin@host/configured"


def test_resolve_app_url_aido_db_dsn_is_an_override_and_warns(monkeypatch, caplog):
    # AIDO_DB_DSN is an explicit local-dev override and wins over the substrate DSN.
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    monkeypatch.setenv("AIDO_DB_DSN", "postgresql://dev@localhost/aido")
    assert db_engine.resolve_app_url() == "postgresql://dev@localhost/aido"
    assert "AIDO_DB_DSN overrides AIDO_PLATFORM_DATABASE_URL" in caplog.text


def test_resolve_app_url_uses_test_sqlite_opt_in():
    # T-04: no silent fallback — but the autouse fixture sets AIDO_TEST_DB_URL (the
    # explicit test-harness SQLite opt-in), which resolve_app_url honors at lowest
    # precedence, so unit tests still get a hermetic SQLite engine.
    url = db_engine.resolve_app_url()
    assert url.startswith("sqlite:///")


def test_resolve_app_url_raises_when_no_dsn(monkeypatch):
    # T-04 Postgres-only fail-fast: strip even the test opt-in → no DSN resolves.
    monkeypatch.delenv("AIDO_TEST_DB_URL", raising=False)
    import pytest

    with pytest.raises(db_engine.SubstrateDSNMissing, match="Postgres-only"):
        db_engine.resolve_app_url()


def test_resolve_admin_url_prefers_admin_dsn(monkeypatch):
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/platform")
    assert db_engine.resolve_admin_url() == "postgresql://admin@host/platform"


def test_resolve_admin_url_falls_back_to_app_url_for_single_role_db(monkeypatch):
    # Single-role/test DB: no admin DSN → the admin resolver reuses the app URL.
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    assert db_engine.resolve_admin_url() == "postgresql://app@host/platform"


def test_dsn_precedence_uses_override_then_app_and_admin_then_app(monkeypatch):
    """The documented precedence must not silently divert a machine from substrate."""
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://app@host/platform")
    monkeypatch.setenv("AIDO_DB_DSN", "postgresql://dev@localhost/aido")
    monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/platform")
    assert db_engine.resolve_app_url() == "postgresql://dev@localhost/aido"
    assert db_engine.resolve_admin_url() == "postgresql://admin@host/platform"

    monkeypatch.delenv("AIDO_DB_DSN")
    monkeypatch.delenv("AIDO_PLATFORM_ADMIN_DATABASE_URL")
    assert db_engine.resolve_app_url() == "postgresql://app@host/platform"
    assert db_engine.resolve_admin_url() == "postgresql://app@host/platform"


def test_db_schema_reads_env(monkeypatch):
    assert db_engine.db_schema() is None
    monkeypatch.setenv("AIDO_DB_SCHEMA", "aido")
    assert db_engine.db_schema() == "aido"


def test_migrations_env_delegates_to_admin_resolver():
    # Alembic's env.py isn't importable standalone (alembic.context.config only
    # exists mid-migration), so verify at the source level that _get_url resolves the
    # ADMIN DSN via resolve_admin_url — never AIDO_DB_DSN or the app resolver directly
    # (the app role has no CREATE; admin/app role split / db_roles.py). The precedence itself is
    # covered by the resolve_admin_url tests above.
    from pathlib import Path

    env_src = (Path(__file__).parent.parent / "src/aido/migrations/env.py").read_text()
    assert "resolve_admin_url()" in env_src
    assert 'os.environ.get("AIDO_DB_DSN")' not in env_src  # no stale app-DSN read


def test_hermetic_isolation_no_substrate_leak():
    # The autouse fixture strips AIDO_PLATFORM_DATABASE_URL and points AIDO_TEST_DB_URL at a
    # per-test SQLite file, so a runtime engine never silently connects to the live
    # substrate in a unit test.
    assert db_engine.resolve_app_url().startswith("sqlite:///")
