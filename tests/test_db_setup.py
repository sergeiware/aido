"""Tests for db_setup.py — setup wizard and migrate command.

Tests mock subprocess and filesystem operations; no real Postgres required.
Covers:
- sudo detection (_has_sudo / _postgres_installed)
- Hard human gate: no sudo + no postgres → exit code 1, no partial state
- External DSN flow: --dsn validates, writes to ~/.bashrc
- Idempotency: role/DB already exists → steps skipped
- _write_dsn_to_bashrc: creates, appends, and updates
- migrate_db: calls alembic upgrade head; falls back to SQLite when no DSN
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from aido.db_setup import (
    _build_local_dsn,
    _has_sudo,
    _postgres_installed,
    _write_dsn_to_bashrc,
    migrate_db,
    setup_db,
)

# ---------------------------------------------------------------------------
# _has_sudo
# ---------------------------------------------------------------------------


class TestHasSudo:
    def test_returns_true_when_sudo_n_succeeds(self):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            assert _has_sudo() is True
            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert cmd == ["sudo", "-n", "true"]

    def test_returns_false_when_sudo_n_fails(self):
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1)
            assert _has_sudo() is False

    def test_returns_false_on_oserror(self):
        with patch("subprocess.run", side_effect=OSError):
            assert _has_sudo() is False

    def test_returns_false_on_timeout(self):
        import subprocess

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("sudo", 5)):
            assert _has_sudo() is False


# ---------------------------------------------------------------------------
# _postgres_installed
# ---------------------------------------------------------------------------


class TestPostgresInstalled:
    def test_returns_true_when_psql_in_path(self):
        with patch("shutil.which", return_value="/usr/bin/psql"):
            assert _postgres_installed() is True

    def test_returns_false_when_psql_not_found(self):
        with patch("shutil.which", return_value=None):
            assert _postgres_installed() is False


# ---------------------------------------------------------------------------
# _write_dsn_to_bashrc
# ---------------------------------------------------------------------------


class TestWriteDsnToBashrc:
    def test_creates_bashrc_when_missing(self, tmp_path):
        bashrc = tmp_path / ".bashrc"
        with patch("pathlib.Path.home", return_value=tmp_path):
            _write_dsn_to_bashrc("postgresql+psycopg://aido@localhost/aido")
        assert "export AIDO_DB_DSN=postgresql+psycopg://aido@localhost/aido" in bashrc.read_text()

    def test_appends_to_existing_bashrc(self, tmp_path):
        bashrc = tmp_path / ".bashrc"
        bashrc.write_text("export PATH=/usr/local/bin:$PATH\n")
        with patch("pathlib.Path.home", return_value=tmp_path):
            _write_dsn_to_bashrc("postgresql+psycopg://aido@localhost/aido")
        content = bashrc.read_text()
        assert "PATH" in content
        assert "export AIDO_DB_DSN=postgresql+psycopg://aido@localhost/aido" in content

    def test_updates_existing_dsn_line(self, tmp_path):
        bashrc = tmp_path / ".bashrc"
        bashrc.write_text('export AIDO_DB_DSN="postgresql+psycopg://old@localhost/old"\n')
        with patch("pathlib.Path.home", return_value=tmp_path):
            _write_dsn_to_bashrc("postgresql+psycopg://aido@localhost/aido")
        content = bashrc.read_text()
        assert "old" not in content
        assert "export AIDO_DB_DSN=postgresql+psycopg://aido@localhost/aido" in content
        # Must not duplicate
        assert content.count("AIDO_DB_DSN") == 1

    def test_idempotent_write(self, tmp_path):
        bashrc = tmp_path / ".bashrc"
        dsn = "postgresql+psycopg://aido@localhost/aido"
        with patch("pathlib.Path.home", return_value=tmp_path):
            _write_dsn_to_bashrc(dsn)
            _write_dsn_to_bashrc(dsn)
        content = bashrc.read_text()
        assert content.count("AIDO_DB_DSN") == 1


# ---------------------------------------------------------------------------
# setup_db — hard human gate (no sudo + no postgres)
# ---------------------------------------------------------------------------


class TestSetupDbHardGate:
    def test_exits_nonzero_when_no_sudo_and_no_postgres(self, capsys):
        with (
            patch("aido.db_setup._postgres_installed", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=False),
        ):
            rc = setup_db()
        assert rc == 1
        captured = capsys.readouterr()
        assert "no sudo" in captured.err.lower() or "sudo" in captured.err.lower()

    def test_no_bashrc_written_on_hard_gate(self, tmp_path, capsys):
        bashrc = tmp_path / ".bashrc"
        with (
            patch("aido.db_setup._postgres_installed", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=False),
            patch("pathlib.Path.home", return_value=tmp_path),
        ):
            setup_db()
        assert not bashrc.exists()


# ---------------------------------------------------------------------------
# setup_db — external DSN flow
# ---------------------------------------------------------------------------


class TestSetupDbExternalDsn:
    def test_validates_and_writes_dsn(self, tmp_path, capsys):
        dsn = "postgresql+psycopg://aido@remotehost/aido"
        with (
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc") as mock_write,
            patch("aido.db_setup._run_migrate"),
        ):
            rc = setup_db(dsn=dsn)
        assert rc == 0
        mock_write.assert_called_once_with(dsn)

    def test_returns_1_when_dsn_invalid(self, capsys):
        dsn = "postgresql+psycopg://bad@host/db"
        with patch("aido.db_setup._validate_dsn", return_value=False):
            rc = setup_db(dsn=dsn)
        assert rc == 1
        captured = capsys.readouterr()
        assert "error" in captured.err.lower()

    def test_skips_local_postgres_install(self):
        dsn = "postgresql+psycopg://aido@remotehost/aido"
        with (
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc"),
            patch("aido.db_setup._run_migrate"),
            patch("aido.db_setup._postgres_installed") as mock_pi,
        ):
            setup_db(dsn=dsn)
        mock_pi.assert_not_called()


# ---------------------------------------------------------------------------
# setup_db — local postgres, already installed
# ---------------------------------------------------------------------------


class TestSetupDbLocalAlreadyInstalled:
    def _make_run(self, *, role_exists: bool, db_exists: bool):
        """Build a mock _run_psql_as_postgres that returns expected query results."""

        def fake_psql(sql: str):
            m = MagicMock()
            m.returncode = 0
            if "pg_roles" in sql:
                m.stdout = "1 row" if role_exists else "0 rows"
            elif "pg_database" in sql:
                m.stdout = "1 row" if db_exists else "0 rows"
            else:
                m.stdout = ""
            return m

        return fake_psql

    def test_skips_role_creation_when_exists(self, capsys):
        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=True),
            patch("aido.db_setup._current_user_can_create_role_and_database", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=True),
            patch(
                "aido.db_setup._run_psql_as_postgres",
                side_effect=self._make_run(role_exists=True, db_exists=True),
            ),
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc"),
            patch("aido.db_setup._run_migrate"),
        ):
            rc = setup_db()
        assert rc == 0
        out = capsys.readouterr().out
        assert "already exists" in out

    def test_creates_role_when_missing(self, capsys):
        calls = []

        def fake_psql(sql: str):
            calls.append(sql)
            m = MagicMock()
            m.returncode = 0
            if "pg_roles" in sql:
                m.stdout = "0 rows"
            elif "pg_database" in sql:
                m.stdout = "1 row"
            else:
                m.stdout = ""
            return m

        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=True),
            patch("aido.db_setup._current_user_can_create_role_and_database", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=True),
            patch("aido.db_setup._run_psql_as_postgres", side_effect=fake_psql),
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc"),
            patch("aido.db_setup._run_migrate"),
        ):
            rc = setup_db()
        assert rc == 0
        create_calls = [c for c in calls if "CREATE ROLE" in c]
        assert len(create_calls) == 1

    def test_uses_current_postgres_superuser_without_sudo(self):
        calls = []

        def fake_psql(sql: str):
            calls.append(sql)
            result = MagicMock(returncode=0, stdout="")
            if "pg_roles" in sql or "pg_database" in sql:
                result.stdout = "0 rows"
            return result

        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=True),
            patch("aido.db_setup._current_user_can_create_role_and_database", return_value=True),
            patch("aido.db_setup._run_psql_as_current_user", side_effect=fake_psql),
            patch("aido.db_setup._run_psql_as_postgres") as mock_sudo_psql,
            patch("aido.db_setup._has_sudo") as mock_has_sudo,
            patch("aido.db_setup._ensure_pg_hba_trust") as mock_hba,
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc"),
            patch("aido.db_setup._run_migrate"),
        ):
            rc = setup_db()

        assert rc == 0
        assert "CREATE ROLE aido LOGIN;" in calls
        assert "CREATE DATABASE aido OWNER aido;" in calls
        mock_sudo_psql.assert_not_called()
        mock_has_sudo.assert_not_called()
        mock_hba.assert_not_called()

    def test_uses_existing_sudo_postgres_path_when_current_user_lacks_privileges(self):
        calls = []

        def fake_psql(sql: str):
            calls.append(sql)
            result = MagicMock(returncode=0, stdout="")
            if "pg_roles" in sql or "pg_database" in sql:
                result.stdout = "0 rows"
            return result

        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=True),
            patch("aido.db_setup._current_user_can_create_role_and_database", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=True),
            patch("aido.db_setup._run_psql_as_postgres", side_effect=fake_psql),
            patch("aido.db_setup._ensure_pg_hba_trust") as mock_hba,
            patch("aido.db_setup._validate_dsn", return_value=True),
            patch("aido.db_setup._write_dsn_to_bashrc"),
            patch("aido.db_setup._run_migrate"),
        ):
            rc = setup_db()

        assert rc == 0
        assert "CREATE ROLE aido LOGIN;" in calls
        assert "CREATE DATABASE aido OWNER aido;" in calls
        mock_hba.assert_called_once_with("aido", "aido")

    def test_fails_actionably_without_current_user_privileges_or_sudo(self, capsys):
        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=True),
            patch("aido.db_setup._current_user_can_create_role_and_database", return_value=False),
            patch("aido.db_setup._has_sudo", return_value=False),
        ):
            rc = setup_db()

        assert rc == 1
        assert "CREATEROLE/CREATEDB" in capsys.readouterr().err

    def test_returns_1_when_service_not_running(self, capsys):
        with (
            patch("aido.db_setup._postgres_installed", return_value=True),
            patch("aido.db_setup._ensure_pg_service_started", return_value=False),
        ):
            rc = setup_db()
        assert rc == 1


# ---------------------------------------------------------------------------
# _build_local_dsn
# ---------------------------------------------------------------------------


class TestBuildLocalDsn:
    def test_default_role_and_db(self):
        dsn = _build_local_dsn()
        assert dsn == "postgresql+psycopg://aido@localhost/aido"

    def test_custom_role_and_db(self):
        dsn = _build_local_dsn(role="myuser", db="mydb")
        assert "myuser" in dsn
        assert "mydb" in dsn


# ---------------------------------------------------------------------------
# migrate_db
# ---------------------------------------------------------------------------


class TestMigrateDb:
    def test_migrate_db_calls_run_migrate(self):
        with patch("aido.db_setup._run_migrate") as mock_migrate:
            migrate_db()
        mock_migrate.assert_called_once()

    def test_run_migrate_calls_alembic_upgrade(self, monkeypatch, tmp_path, capsys):
        from aido.db_setup import _run_migrate

        monkeypatch.delenv("AIDO_DB_DSN", raising=False)
        monkeypatch.setenv("AIDO_HOME", str(tmp_path))

        fake_ctx = MagicMock()
        fake_ctx.get_current_revision.return_value = "abc1234"

        with (
            patch("alembic.config.Config"),
            patch("alembic.command.upgrade") as mock_upgrade,
            patch("alembic.runtime.migration.MigrationContext.configure", return_value=fake_ctx),
            patch("sqlalchemy.create_engine") as mock_engine_cls,
        ):
            mock_engine_cls.return_value.__enter__ = MagicMock(
                return_value=mock_engine_cls.return_value
            )
            mock_engine_cls.return_value.connect.return_value.__enter__ = MagicMock(
                return_value=MagicMock()
            )
            mock_engine_cls.return_value.connect.return_value.__exit__ = MagicMock(
                return_value=False
            )
            _run_migrate()

        mock_upgrade.assert_called_once()
