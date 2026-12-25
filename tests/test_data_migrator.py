"""TASK-0 T-05 — the one-shot legacy data migrator (reflection.db → substrate).

These tests exercise the storage-agnostic parts: reading the legacy SQLite *source*
(permitted — it is the real on-disk legacy format, not a Postgres stand-in), the
column-filtering, the parents-first ordering invariant, and the report accounting.
The Postgres write path (ON CONFLICT insert + sequence reset) is exercised live at
cutover against the box, not here.
"""

from __future__ import annotations

import sqlite3

from aido.migrations.data_migrator import (
    MIGRATION_ORDER,
    MigrationReport,
    TableReport,
    filter_payload,
    read_source_rows,
)
from aido.substrate_domains import schema_for_table


def _seed_source() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.execute(
        "CREATE TABLE experience_bank (id INTEGER PRIMARY KEY, run_id TEXT, query_summary TEXT)"
    )
    c.executemany(
        "INSERT INTO experience_bank (id, run_id, query_summary) VALUES (?,?,?)",
        [(1, "r1", "alpha"), (2, "r2", "beta")],
    )
    c.commit()
    return c


def test_read_source_rows_returns_dicts():
    conn = _seed_source()
    rows = read_source_rows(conn, "experience_bank")
    assert rows == [
        {"id": 1, "run_id": "r1", "query_summary": "alpha"},
        {"id": 2, "run_id": "r2", "query_summary": "beta"},
    ]


def test_read_source_rows_absent_table_is_empty_not_error():
    conn = _seed_source()
    assert read_source_rows(conn, "table_that_never_existed") == []


def test_filter_payload_drops_source_only_columns():
    # SQLite FTS shadow / legacy columns absent on the target must not be inserted.
    row = {"id": 1, "run_id": "r1", "query_summary": "x", "fts_rowid": 99}
    target_cols = {"id", "run_id", "query_summary", "query_summary_tsv"}
    # query_summary_tsv is generated (target-only) — filter keeps only source∩target.
    assert filter_payload(row, target_cols) == {"id": 1, "run_id": "r1", "query_summary": "x"}


def test_migration_order_is_parents_first():
    # run_metrics (the former FK parent) must precede its children.
    order = list(MIGRATION_ORDER)
    for child in ("experience_bank", "improvement_proposals", "reflection_audit_log"):
        assert order.index("run_metrics") < order.index(child)


def test_every_ordered_table_maps_to_a_domain_schema():
    # No table is migrated without a known destination schema.
    for t in MIGRATION_ORDER:
        assert schema_for_table(t) in {"aido", "aido_obs", "loop", "analyzer"}


def test_report_accounting():
    rep = MigrationReport(
        tables=[
            TableReport("experience_bank", read=14, inserted=14),
            TableReport("improvement_proposals", read=63, inserted=60, skipped=3),
        ]
    )
    assert rep.total_read == 77
    assert rep.total_inserted == 74
    assert rep.total_skipped == 3
    assert "77 read" in rep.summary()


# --- T-03 file-store backfill (runs on the hermetic SQLite engine) ---


def test_migrate_file_stores_backfills_durable_stores(tmp_path):
    import json

    from aido.build_manifest import load_manifest
    from aido.migrations.data_migrator import migrate_file_stores
    from aido.run_status_store import list_runs, load_hot_config

    home = tmp_path / ".aido"
    (home / "builds").mkdir(parents=True)
    (home / "hot-config").mkdir(parents=True)
    (home / "builds" / "task-a.json").write_text(
        json.dumps({"task_id": "task-a", "spec": "do a", "status": "planned"})
    )
    (home / "runs.json").write_text(
        json.dumps(
            [{"thread_id": "th-1", "graph_type": "research", "query": "q", "started_at": 100.0}]
        )
    )
    (home / "hot-config" / "th-1.json").write_text(json.dumps({"synthesis_call_s": 1800}))

    report = migrate_file_stores(home=home)

    assert report.stores["build_manifests"] == 1
    assert report.stores["run_status_registry"] == 1
    assert report.stores["hot_config"] == 1
    assert load_manifest("task-a").spec == "do a"
    assert any(r["thread_id"] == "th-1" for r in list_runs())
    assert load_hot_config("th-1") == {"synthesis_call_s": 1800}


def test_migrate_file_stores_is_idempotent(tmp_path):
    import json

    from aido.migrations.data_migrator import migrate_file_stores
    from aido.run_status_store import list_runs

    home = tmp_path / ".aido"
    home.mkdir(parents=True)
    (home / "runs.json").write_text(
        json.dumps(
            [{"thread_id": "th-dup", "graph_type": "research", "query": "q", "started_at": 1.0}]
        )
    )
    migrate_file_stores(home=home)
    migrate_file_stores(home=home)  # re-run must not duplicate (upsert on thread_id)
    assert sum(1 for r in list_runs() if r["thread_id"] == "th-dup") == 1
