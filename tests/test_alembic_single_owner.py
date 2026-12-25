"""TASK-0 T-09 — Alembic is the single owner of aido's table DDL.

Guard: the store modules must contain NO raw ``CREATE TABLE`` DDL. Every aido
table is defined once, in ``migrations/versions`` (verified end-to-end by
``test_init_schema``). If a module re-introduces an imperative ``CREATE TABLE``
(the drift T-09 removed), this fails naming it.
"""

from __future__ import annotations

import re
from pathlib import Path

# Modules that previously carried private raw-DDL schema creation.
_STORE_MODULES = (
    "src/aido/reflection_db.py",
    "src/aido/tracking/usage_db.py",
    "src/aido/run_trace.py",
)

# Match executable DDL — a table name (identifier or quote) must follow TABLE /
# IF NOT EXISTS. This skips prose mentions like ``CREATE TABLE`` in docstrings
# (backticks, no whitespace-then-identifier), catching only real CREATE TABLE DDL.
_CREATE_TABLE_RE = re.compile(r'CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\w"]', re.IGNORECASE)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_raw_create_table_in_store_modules():
    offenders = []
    for rel in _STORE_MODULES:
        src = (_REPO_ROOT / rel).read_text()
        if _CREATE_TABLE_RE.search(src):
            offenders.append(rel)
    assert not offenders, (
        "raw CREATE TABLE DDL found outside Alembic in: "
        f"{offenders} — table DDL must live in migrations/versions (TASK-0 T-09)."
    )


def test_all_table_ddl_lives_in_migrations():
    # Sanity: the migrations dir DOES define tables (so the guard above isn't
    # trivially satisfied by there being no DDL anywhere).
    versions = _REPO_ROOT / "src/aido/migrations/versions"
    all_src = "\n".join(p.read_text() for p in versions.glob("0*.py"))
    assert "create_table" in all_src or _CREATE_TABLE_RE.search(all_src)
