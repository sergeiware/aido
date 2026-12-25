"""One-shot idempotent data migrator: legacy ``~/.aido/reflection.db`` → substrate (TASK-0 T-05 / D-3).

Copies the historical reflection/telemetry rows out of the legacy SQLite file into
their Postgres domain-schema tables, once, at cutover. Design points:

- **Idempotent** — every insert is ``ON CONFLICT (pk) DO NOTHING``, so re-running the
  migrator never duplicates or errors; a partial run resumes cleanly.
- **Preserves source ids** — the source primary key is carried across verbatim (so
  existing cross-references stay valid); the serial sequence is then reset past the
  max id so future inserts don't collide.
- **Parents-first** — tables are migrated in dependency order (``run_metrics`` before
  its former children), so any surviving FK is satisfiable. (Per #253 the reflection
  FKs to run_metrics are dropped in migration 0007, but the ordering is kept correct.)
- **Skip + report** — a malformed source row (missing a NOT-NULL value) is skipped and
  counted, never aborting the run; the per-table report is returned to the caller.
- **Column-safe** — only columns present in BOTH the source row and the target table
  are inserted; Postgres generated columns (e.g. experience_bank.query_summary_tsv) are
  excluded and repopulate themselves.

Scope: the SQLite ``reflection.db`` tables (``migrate_all``) **and** the ``~/.aido`` JSON/
YAML/log file stores (``migrate_file_stores``, T-03). The file backfill covers only the
**durable, upsert-safe** stores — ``builds/`` → ``build_manifests``, ``logs/`` →
``run_usage`` (re-parse), ``runs.json`` → ``run_status`` registry, ``hot-config/`` →
``run_status.hot_config``. It intentionally **skips** the transient operational stores
(``status/`` live snapshots + ``pause/`` signals — dead on a fresh machine) and the
append-only observability streams (``progress/``, ``cli_telemetry.jsonl``,
``spend-reports.jsonl`` — non-idempotent local dev telemetry that would pollute the shared
substrate); those are recreated by live writes going forward.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import MetaData, Table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from aido.substrate_domains import schema_for_table

# Dependency order (parents before children). run_metrics first even though it is empty
# and its child FKs are dropped (0007) — correct ordering is cheap insurance.
MIGRATION_ORDER: tuple[str, ...] = (
    "run_metrics",
    "runs",
    "circuit_breaker",
    "experience_bank",
    "improvement_proposals",
    "reflection_audit_log",
    "doc_feedback",
    "doc_suggestions",
    "prompt_feedback",
    "token_events",
)

# Tables whose integer ``id`` primary key is a Postgres identity/serial — after inserting
# rows with explicit ids the sequence must be advanced past max(id).
_SERIAL_PK_TABLES: frozenset[str] = frozenset(
    {"experience_bank", "improvement_proposals", "reflection_audit_log"}
)


@dataclass
class TableReport:
    table: str
    read: int = 0
    inserted: int = 0
    existing: int = 0  # already present (ON CONFLICT DO NOTHING)
    skipped: int = 0  # malformed / missing required value
    errors: list[str] = field(default_factory=list)


@dataclass
class MigrationReport:
    tables: list[TableReport] = field(default_factory=list)

    @property
    def total_read(self) -> int:
        return sum(t.read for t in self.tables)

    @property
    def total_inserted(self) -> int:
        return sum(t.inserted for t in self.tables)

    @property
    def total_skipped(self) -> int:
        return sum(t.skipped for t in self.tables)

    def summary(self) -> str:
        lines = [
            f"  {t.table}: read={t.read} inserted={t.inserted} existing={t.existing} skipped={t.skipped}"
            + (f"  ⚠ {len(t.errors)} errors" if t.errors else "")
            for t in self.tables
        ]
        head = (
            f"Data migration: {self.total_inserted} inserted / {self.total_read} read"
            f" / {self.total_skipped} skipped across {len(self.tables)} tables"
        )
        return "\n".join([head, *lines])


def read_source_rows(sqlite_conn: sqlite3.Connection, table: str) -> list[dict]:
    """Read every row of ``table`` from the legacy SQLite source as a list of dicts.

    Returns ``[]`` if the table is absent (the source predates that table). Reading the
    real SQLite *source* is not "testing on SQLite" — it is the legacy on-disk format.
    """
    exists = sqlite_conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    if not exists:
        return []
    sqlite_conn.row_factory = sqlite3.Row
    cur = sqlite_conn.execute(f'SELECT * FROM "{table}"')
    return [dict(r) for r in cur.fetchall()]


def filter_payload(row: dict, target_cols: set[str]) -> dict:
    """Keep only the row keys that are real (non-generated) target columns.

    Drops source-only columns (e.g. SQLite FTS shadow columns) and any target column the
    source lacks; generated columns are excluded by the caller building ``target_cols``.
    """
    return {k: v for k, v in row.items() if k in target_cols}


def _target_columns(table_obj: Table) -> tuple[set[str], list[str]]:
    """(insertable column names, primary-key column names) for a reflected target table.

    Postgres generated columns (``Computed``) are excluded — they cannot be written and
    repopulate from their source columns.
    """
    insertable = {c.name for c in table_obj.columns if c.computed is None}
    pk = [c.name for c in table_obj.primary_key.columns]
    return insertable, pk


def _reset_sequence(target_conn, schema: str, table: str, pk_col: str = "id") -> None:
    """Advance a serial/identity sequence past the max migrated id (Postgres only)."""
    target_conn.execute(
        text(
            "SELECT setval("
            "  pg_get_serial_sequence(:qual, :pk),"
            "  GREATEST(COALESCE((SELECT MAX(" + pk_col + f') FROM "{schema}"."{table}"), 0), 1),'
            "  true)"
        ),
        {"qual": f"{schema}.{table}", "pk": pk_col},
    )


def migrate_table(sqlite_conn: sqlite3.Connection, target_conn, table: str) -> TableReport:
    """Copy one table's rows into its Postgres domain-schema table, idempotently."""
    report = TableReport(table=table)
    rows = read_source_rows(sqlite_conn, table)
    report.read = len(rows)
    if not rows:
        return report

    schema = schema_for_table(table)
    tbl = Table(table, MetaData(), schema=schema, autoload_with=target_conn)
    target_cols, pk_cols = _target_columns(tbl)
    required = {
        c.name
        for c in tbl.columns
        if not c.nullable and c.default is None and c.server_default is None and c.computed is None
    }

    for row in rows:
        payload = filter_payload(row, target_cols)
        missing = [c for c in required if payload.get(c) is None]
        if missing:
            report.skipped += 1
            report.errors.append(f"row id={row.get('id', '?')}: missing required {missing}")
            continue
        stmt = pg_insert(tbl).values(**payload)
        if pk_cols:
            # RETURNING distinguishes a real insert from an ON CONFLICT skip reliably —
            # rowcount reports 1 even for a skipped conflict, so it can't tell them apart.
            stmt = stmt.on_conflict_do_nothing(index_elements=pk_cols).returning(tbl.c[pk_cols[0]])
            inserted = target_conn.execute(stmt).fetchone() is not None
        else:
            inserted = bool(target_conn.execute(stmt).rowcount)
        if inserted:
            report.inserted += 1
        else:
            report.existing += 1

    if report.inserted and table in _SERIAL_PK_TABLES and "id" in pk_cols:
        _reset_sequence(target_conn, schema, table)
    return report


def migrate_all(source_path: str | Path, target_engine: Engine) -> MigrationReport:
    """Run the full one-shot migration inside a single transaction.

    Idempotent: safe to re-run. Raises if the source file is missing (never a silent
    no-op — that would read as "nothing to migrate" when the real cause is a bad path).
    """
    src = Path(source_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"legacy source DB not found: {src}")

    report = MigrationReport()
    sqlite_conn = sqlite3.connect(str(src))
    try:
        with target_engine.begin() as target_conn:
            for table in MIGRATION_ORDER:
                report.tables.append(migrate_table(sqlite_conn, target_conn, table))
    finally:
        sqlite_conn.close()
    return report


# --- T-03: ~/.aido file-store backfill (durable, upsert-safe stores only) ---


@dataclass
class FileStoreReport:
    """Per-store counts for the ~/.aido file → Postgres backfill."""

    stores: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        head = f"File-store backfill: {sum(self.stores.values())} records across {len(self.stores)} stores"
        lines = [f"  {name}: {n}" for name, n in self.stores.items()]
        return "\n".join([head, *lines])


def _aido_home(home: str | Path | None) -> Path:
    import os

    if home:
        return Path(home).expanduser()
    return Path(os.environ.get("AIDO_HOME") or (Path.home() / ".aido")).expanduser()


def migrate_file_stores(home: str | Path | None = None) -> FileStoreReport:
    """One-shot idempotent backfill of the durable ~/.aido file stores → Postgres.

    Replays each legacy file through its (upsert-based) accessor, so re-running never
    duplicates. Covers builds/ → build_manifests, logs/ → run_usage (re-parse),
    runs.json → run_status registry, hot-config/ → run_status.hot_config. Transient
    (status/, pause/, queue/) and append-only (progress/, cli_telemetry, spend-reports)
    stores are intentionally skipped — see the module docstring.
    """
    base = _aido_home(home)
    report = FileStoreReport()

    # builds/<task>.json → build_manifests (upsert on task_id)
    from aido.build_manifest import BuildManifest, save_manifest

    n = 0
    builds_dir = base / "builds"
    if builds_dir.is_dir():
        for path in sorted(builds_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            save_manifest(
                BuildManifest(
                    task_id=data.get("task_id", path.stem),
                    spec=data.get("spec", ""),
                    project_root=data.get("project_root", ""),
                    base_branch=data.get("base_branch", "main"),
                    created_at=data.get("created_at", ""),
                    updated_at=data.get("updated_at", ""),
                    status=data.get("status", "new"),
                    go_config=data.get("go_config", {}),
                    research_output=data.get("research_output"),
                    plan_output=data.get("plan_output"),
                    implement_output=data.get("implement_output"),
                    verify_output=data.get("verify_output"),
                    review_output=data.get("review_output"),
                    pr_url=data.get("pr_url", ""),
                    runs=data.get("runs", []),
                )
            )
            n += 1
    report.stores["build_manifests"] = n

    # logs/<thread>.log → run_usage (parse_run_log materializes; upsert on thread_id+model)
    from aido.cli_backends import parse_run_log

    n = 0
    logs_dir = base / "logs"
    if logs_dir.is_dir():
        for path in sorted(logs_dir.glob("*.log")):
            if parse_run_log(str(path)) is not None:
                n += 1
    report.stores["run_usage_logs"] = n

    # runs.json → run_status registry (upsert on thread_id)
    from aido import run_status_store

    n = 0
    runs_json = base / "runs.json"
    if runs_json.is_file():
        try:
            entries = json.loads(runs_json.read_text())
        except (OSError, json.JSONDecodeError):
            entries = []
        for entry in entries:
            tid = entry.get("thread_id")
            if not tid:
                continue
            run_status_store.register(
                tid,
                entry.get("graph_type", ""),
                entry.get("query", ""),
                entry.get("started_at", 0.0),
            )
            n += 1
    report.stores["run_status_registry"] = n

    # hot-config/<thread>.json → run_status.hot_config (upsert on thread_id)
    n = 0
    hot_dir = base / "hot-config"
    if hot_dir.is_dir():
        for path in sorted(hot_dir.glob("*.json")):
            try:
                overrides = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            run_status_store.write_hot_config(path.stem, overrides)
            n += 1
    report.stores["hot_config"] = n

    return report
