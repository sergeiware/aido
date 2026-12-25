"""TASK-0 — the substrate-target preflight guard (c-sw-2 SQLite-fallback-trap flag).

Pure-logic (no DB): bootstrap must refuse to provision when the admin DSN resolves
to the SQLite fallback instead of the substrate Postgres, and describe_target must
summarize a DSN without leaking the password.
"""

from __future__ import annotations

import pytest

from aido import substrate_domains as sd


def test_describe_target_hides_password():
    s = sd.describe_target("postgresql://user:SECRET@10.0.0.1:5432/platform")
    assert "SECRET" not in s
    assert "host=10.0.0.1" in s
    assert "db=platform" in s


def test_describe_target_flags_sqlite():
    s = sd.describe_target("sqlite:////home/x/.aido/reflection.db")
    assert "sqlite" in s.lower()
    assert "LOCAL FILE" in s


def test_assert_substrate_target_refuses_sqlite(monkeypatch):
    # No substrate DSNs → resolve_admin_url falls back to the SQLite reflection.db.
    for var in ("AIDO_PLATFORM_ADMIN_DATABASE_URL", "AIDO_PLATFORM_DATABASE_URL", "AIDO_DB_DSN"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="non-Postgres target"):
        sd.assert_substrate_target()


def test_assert_substrate_target_accepts_postgres(monkeypatch):
    monkeypatch.setenv("AIDO_PLATFORM_ADMIN_DATABASE_URL", "postgresql://admin@host/platform")
    sd.assert_substrate_target()  # does not raise


def test_bootstrap_substrate_asserts_target_before_registering(monkeypatch):
    # The guard must run BEFORE register_domains, so a misconfigured env fails fast
    # without attempting any provisioning.
    for var in ("AIDO_PLATFORM_ADMIN_DATABASE_URL", "AIDO_PLATFORM_DATABASE_URL", "AIDO_DB_DSN"):
        monkeypatch.delenv(var, raising=False)
    called = []
    monkeypatch.setattr(sd, "register_domains", lambda: called.append("registered"))
    with pytest.raises(RuntimeError, match="Refusing to provision"):
        sd.bootstrap_substrate()
    assert called == []  # never reached registration
