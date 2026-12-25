"""aido db setup wizard and migrate command.

Setup flow:
  1. If --dsn provided: validate connection, write to ~/.bashrc, run migrations.
  2. If Postgres already installed: skip install, create role/DB if needed.
  3. If not installed + sudo available: apt install postgresql, create role/DB.
  4. If not installed + no sudo: hard human gate, non-zero exit.

All steps are idempotent — re-running on a configured machine is safe.

Migrate flow:
  Runs `alembic upgrade head` against the substrate (admin DSN). Postgres-only
  (TASK-0 T-04) — fails fast if no substrate DSN resolves; no SQLite fallback.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _has_sudo() -> bool:
    """Return True if non-interactive sudo is available."""
    try:
        result = subprocess.run(
            ["sudo", "-n", "true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _postgres_installed() -> bool:
    """Return True if psql is in PATH."""
    return shutil.which("psql") is not None


def _pg_service_running() -> bool:
    """Return True if the local postgres service is accepting connections."""
    try:
        result = subprocess.run(
            ["pg_isready", "-q"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _run_psql_as_postgres(sql: str) -> subprocess.CompletedProcess:
    """Run a SQL command as the postgres superuser."""
    return subprocess.run(
        ["sudo", "-u", "postgres", "psql", "-c", sql],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _run_psql_as_current_user(sql: str) -> subprocess.CompletedProcess:
    """Run a SQL command directly as the invoking Postgres user."""
    return subprocess.run(
        ["psql", "-d", "postgres", "-c", sql],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def _current_user_can_create_role_and_database() -> bool:
    """Return whether the invoking Postgres user can create the local aido role and DB."""
    try:
        result = subprocess.run(
            [
                "psql",
                "-d",
                "postgres",
                "-tAc",
                "SELECT rolsuper OR (rolcreaterole AND rolcreatedb) FROM pg_roles WHERE rolname = current_user;",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0 and result.stdout.strip() == "t"
    except (OSError, subprocess.TimeoutExpired):
        return False


def _role_exists(role: str, run_psql=None) -> bool:
    runner = run_psql or _run_psql_as_postgres
    result = runner(f"SELECT 1 FROM pg_roles WHERE rolname = '{role}';")
    return "1 row" in result.stdout


def _database_exists(db: str, run_psql=None) -> bool:
    runner = run_psql or _run_psql_as_postgres
    result = runner(f"SELECT 1 FROM pg_database WHERE datname = '{db}';")
    return "1 row" in result.stdout


def _build_local_dsn(role: str = "aido", db: str = "aido") -> str:
    return f"postgresql+psycopg://{role}@localhost/{db}"


def _write_dsn_to_bashrc(dsn: str) -> None:
    """Write or update AIDO_DB_DSN in ~/.bashrc (idempotent)."""
    bashrc = Path.home() / ".bashrc"
    marker = "AIDO_DB_DSN="
    new_line = f"export AIDO_DB_DSN={shlex.quote(dsn)}"

    if bashrc.exists():
        content = bashrc.read_text(encoding="utf-8")
        lines = content.splitlines(keepends=True)
        updated = False
        new_lines = []
        for line in lines:
            if marker in line:
                new_lines.append(new_line + "\n")
                updated = True
            else:
                new_lines.append(line)
        if updated:
            bashrc.write_text("".join(new_lines), encoding="utf-8")
            return
        # Append
        with bashrc.open("a", encoding="utf-8") as f:
            f.write(f"\n{new_line}\n")
    else:
        bashrc.write_text(f"{new_line}\n", encoding="utf-8")


def _validate_dsn(dsn: str) -> bool:
    """Return True if a test connection to the DSN succeeds."""
    try:
        from sqlalchemy import create_engine, text

        eng = create_engine(dsn, connect_args={"connect_timeout": 5})
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        eng.dispose()
        return True
    except Exception:  # noqa: BLE001 — connection test failure returns False (DSN unusable)
        return False


def _ensure_pg_hba_trust(role: str, db: str) -> None:
    """Add a trust rule for role/db on localhost to pg_hba.conf if not already present.

    Ubuntu's default pg_hba.conf uses scram-sha-256 for TCP connections; the aido
    role has no password, so we add a specific trust line before the catch-all.
    Requires sudo (already confirmed available at this point in the setup flow).
    """
    import glob

    hba_files = glob.glob("/etc/postgresql/*/main/pg_hba.conf")
    if not hba_files:
        print("  [Warning] Could not locate pg_hba.conf; skipping trust rule.", file=sys.stderr)
        return

    hba = hba_files[0]
    marker = f"host    {db}            {role}"
    try:
        result = subprocess.run(
            ["sudo", "grep", "-q", marker, hba], capture_output=True, check=False
        )
        if result.returncode == 0:
            print("  pg_hba.conf trust rule already present.")
            return
        # Insert trust line before the first catch-all host line
        trust_line = f"host    {db}            {role}            127.0.0.1/32            trust"
        subprocess.run(
            ["sudo", "sed", "-i", f"/^host.*all.*all.*127\\.0\\.0\\.1/i {trust_line}", hba],
            check=True,
        )
        subprocess.run(["sudo", "systemctl", "reload", "postgresql"], check=True)
        print(f"  Added trust rule for {role}@{db} in pg_hba.conf.")
    except Exception as exc:  # noqa: BLE001 — pg_hba update failure prints warning; setup continues with password auth
        print(f"  [Warning] Could not update pg_hba.conf: {exc}", file=sys.stderr)


def _ensure_pg_service_started() -> bool:
    """Try to start postgres service if not running. Returns True if running after attempt."""
    if _pg_service_running():
        return True
    try:
        # Exit code is deliberately not consulted: the authoritative answer is the
        # re-probe below, which is true even if `service start` reports a warning.
        subprocess.run(
            ["sudo", "service", "postgresql", "start"],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    return _pg_service_running()


# ---------------------------------------------------------------------------
# Setup flows
# ---------------------------------------------------------------------------


def setup_db(dsn: str | None = None) -> int:
    """Run the setup wizard. Returns 0 on success, 1 on failure."""
    if dsn:
        return _setup_external_dsn(dsn)
    return _setup_local_postgres()


def _setup_external_dsn(dsn: str) -> int:
    """Validate an externally provided DSN and write it to ~/.bashrc."""
    print(f"Validating connection: {dsn}")
    if not _validate_dsn(dsn):
        print(
            f"[Error] Could not connect to: {dsn}\n"
            "Check that the DSN is correct and the server is reachable.",
            file=sys.stderr,
        )
        return 1
    print("  Connection OK.")
    _write_dsn_to_bashrc(dsn)
    print("  AIDO_DB_DSN written to ~/.bashrc")
    os.environ["AIDO_DB_DSN"] = dsn
    return 0 if _run_migrate() else 1


def _setup_local_postgres() -> int:
    """Detect, install, and configure a local Postgres instance."""
    # Step 1: install if needed
    if not _postgres_installed():
        print("PostgreSQL not found.")
        if not _has_sudo():
            print(
                "\n[Error] Postgres is not installed and sudo is not available.\n"
                "To proceed, either:\n"
                "  1. Ask your sysadmin to install postgresql and grant you access.\n"
                "  2. Use a remote DB: aido db setup --dsn <connection-string>\n"
                "  3. Run as a user with sudo access and re-run: aido db setup",
                file=sys.stderr,
            )
            return 1
        print("  sudo available — installing postgresql...")
        result = subprocess.run(
            ["sudo", "apt", "install", "-y", "postgresql"],
            timeout=300,
            check=False,
        )
        if result.returncode != 0:
            print("[Error] apt install postgresql failed.", file=sys.stderr)
            return 1
        print("  PostgreSQL installed.")
    else:
        print("PostgreSQL found.")

    # Step 2: ensure service is running
    if not _ensure_pg_service_started():
        print(
            "[Error] PostgreSQL service is not running and could not be started.", file=sys.stderr
        )
        return 1

    # Step 3: create role if missing
    role = "aido"
    db = "aido"
    use_current_user = _current_user_can_create_role_and_database()
    if use_current_user:
        run_psql = _run_psql_as_current_user
    elif _has_sudo():
        run_psql = _run_psql_as_postgres
    else:
        print(
            "[Error] The current PostgreSQL user cannot create roles/databases and sudo is "
            "not available.\n"
            "Connect as a PostgreSQL superuser or CREATEROLE/CREATEDB user, or ask your "
            "sysadmin to grant access.",
            file=sys.stderr,
        )
        return 1

    if not _role_exists(role, run_psql):
        print(f"  Creating role '{role}'...")
        result = run_psql(f"CREATE ROLE {role} LOGIN;")
        if result.returncode != 0:
            print(f"[Error] Failed to create role: {result.stderr}", file=sys.stderr)
            return 1
    else:
        print(f"  Role '{role}' already exists.")

    # Step 4: create database if missing
    if not _database_exists(db, run_psql):
        print(f"  Creating database '{db}'...")
        result = run_psql(f"CREATE DATABASE {db} OWNER {role};")
        if result.returncode != 0:
            print(f"[Error] Failed to create database: {result.stderr}", file=sys.stderr)
            return 1
    else:
        print(f"  Database '{db}' already exists.")

    # Step 4b: ensure pg_hba.conf allows passwordless TCP connection for this role
    if not use_current_user:
        _ensure_pg_hba_trust(role, db)

    # Step 5: build and validate DSN
    dsn = _build_local_dsn(role, db)
    print(f"  Verifying connection: {dsn}")
    if not _validate_dsn(dsn):
        print(f"[Error] Could not connect using {dsn}", file=sys.stderr)
        return 1
    print("  Connection OK.")

    # Step 6: write DSN
    _write_dsn_to_bashrc(dsn)
    print("  AIDO_DB_DSN written to ~/.bashrc")
    os.environ["AIDO_DB_DSN"] = dsn

    # Step 7: run migrations
    return 0 if _run_migrate() else 1


# ---------------------------------------------------------------------------
# Migrate
# ---------------------------------------------------------------------------


def _run_migrate(*, standalone: bool = False) -> bool:
    """Run alembic upgrade head against the configured backend."""
    # Shared migrations use the admin DSN. Standalone provisioning uses the
    # dedicated owner DSN for migrations and for checkpoint setup.
    from aido.db_engine import resolve_admin_url
    from aido.substrate_domains import describe_target

    if standalone:
        dsn = os.environ.get("AIDO_DB_DSN", "")
        if not dsn.startswith("postgresql+psycopg://"):
            raise ValueError("Set AIDO_DB_DSN to a postgresql+psycopg:// URL.")
        print("  Running standalone PostgreSQL migrations")
    else:
        dsn = resolve_admin_url()
        print(f"  Running migrations against: {describe_target(dsn)}")  # credential-safe

    try:
        from alembic import command as alembic_command
        from alembic.config import Config
        from alembic.runtime.migration import MigrationContext
        from sqlalchemy import create_engine

        # Match db_engine.init_schema: migrations ship inside the package and
        # need no repository-level alembic.ini (absent from a wheel install).
        alembic_cfg = Config()
        if standalone:
            alembic_cfg.attributes["standalone_dsn"] = dsn
        else:
            alembic_cfg.set_main_option("sqlalchemy.url", dsn.replace("%", "%%"))
        alembic_cfg.set_main_option("script_location", str(Path(__file__).parent / "migrations"))

        # Read the revision from aido's OWN version table. aido isolates its Alembic
        # bookkeeping into the ``aido`` schema (``_schema.version_table_kwargs``) because
        # it shares the box DB with platform integration's chain; a bare ``MigrationContext.configure``
        # reads ``public.alembic_version`` (platform integration's revision) and misreports aido's state.
        from aido.migrations._schema import version_table_kwargs

        def _aido_revision() -> str | None:
            eng = create_engine(dsn)
            try:
                with eng.connect() as conn:
                    is_pg = conn.dialect.name == "postgresql"
                    ctx = MigrationContext.configure(
                        conn, opts=version_table_kwargs(is_postgres=is_pg)
                    )
                    return ctx.get_current_revision()
            finally:
                eng.dispose()

        print(f"  Current revision: {_aido_revision() or '(none)'}")

        alembic_command.upgrade(alembic_cfg, "head")
        if standalone:
            from aido.graphs import bootstrap_checkpoints_schema

            bootstrap_checkpoints_schema(standalone_dsn=dsn)

        print(f"  Upgraded to: {_aido_revision()}")
        return True

    except Exception as exc:  # noqa: BLE001 — migration failure prints error; aido db state may be stale
        if standalone:
            raise ValueError(
                f"Standalone provisioning failed ({type(exc).__name__}). "
                "Check AIDO_DB_DSN and the database owner's schema permissions."
            ) from None
        print(f"[Error] Migration failed: {exc}", file=sys.stderr)
        return False


def migrate_db(*, standalone: bool = False) -> None:
    """Entry point for `aido db migrate`."""
    if not _run_migrate(standalone=standalone):
        raise SystemExit(1)
