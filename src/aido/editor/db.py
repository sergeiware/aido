"""SQLite query helpers for doc_feedback, doc_suggestions, and research_prompts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

from aido.aido_config import load_platform_settings, projects_root
from aido.optional_deps import platform_env
from aido.reflection_db import get_connection


def _platform_db_path() -> Path | None:
    """Resolve the SQLite usage database when a platform package is configured."""
    module = load_platform_settings().module
    if module is None:
        return None
    package = module.rsplit(".", maxsplit=1)[-1]
    root = platform_env("ROOT")
    directory = Path(root).expanduser() if root else projects_root() / package.replace("_", "-")
    return directory / f"{package}.db"


def _get_platform_conn() -> sqlite3.Connection | None:
    """Return a read-only connection to the platform database, if configured."""
    path = platform_env("DB_PATH")
    if not path:
        candidate = _platform_db_path()
        if candidate is None or not candidate.is_file():
            return None
        path = str(candidate)
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def get_research_prompts(project: str | None = None) -> list[dict]:
    """Get finalized research prompts from the platform integration DB.

    Returns [] silently if the DB is not reachable.
    """
    conn = _get_platform_conn()
    if conn is None:
        return []
    try:
        if project:
            rows = conn.execute(
                "SELECT * FROM research_prompts WHERE project = ? ORDER BY created_at DESC",
                (project,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM research_prompts ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:  # noqa: BLE001 — research prompt fetch failure returns empty list
        return []
    finally:
        conn.close()


def insert_feedback(
    doc_path: str,
    comment: str,
    line_start: int | None = None,
    line_end: int | None = None,
    edited_text: str | None = None,
    conn: Engine | None = None,
) -> int:
    """Insert a doc feedback item. Returns the row ID."""
    eng = conn or get_connection()
    with eng.begin() as c:
        result = c.execute(
            text(
                "INSERT INTO doc_feedback (doc_path, line_start, line_end, comment, edited_text) "
                "VALUES (:doc_path, :line_start, :line_end, :comment, :edited_text)"
            ),
            {
                "doc_path": doc_path,
                "line_start": line_start,
                "line_end": line_end,
                "comment": comment,
                "edited_text": edited_text,
            },
        )
        return result.lastrowid


def get_feedback_for_doc(
    doc_path: str,
    status: str | None = None,
    conn: Engine | None = None,
) -> list[dict]:
    """Get feedback rows for a doc, optionally filtered by status."""
    eng = conn or get_connection()
    with eng.connect() as c:
        if status is not None:
            rows = (
                c.execute(
                    text(
                        "SELECT * FROM doc_feedback "
                        "WHERE doc_path = :doc_path AND status = :status "
                        "ORDER BY created_at ASC"
                    ),
                    {"doc_path": doc_path, "status": status},
                )
                .mappings()
                .all()
            )
        else:
            rows = (
                c.execute(
                    text(
                        "SELECT * FROM doc_feedback "
                        "WHERE doc_path = :doc_path ORDER BY created_at ASC"
                    ),
                    {"doc_path": doc_path},
                )
                .mappings()
                .all()
            )
    return [dict(r) for r in rows]


def get_all_pending_feedback(conn: Engine | None = None) -> list[dict]:
    """Get all pending feedback rows across all docs, newest first."""
    eng = conn or get_connection()
    with eng.connect() as c:
        rows = (
            c.execute(
                text("SELECT * FROM doc_feedback WHERE status = 'pending' ORDER BY created_at DESC")
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def update_feedback_status(
    feedback_id: int,
    status: str,
    conn: Engine | None = None,
) -> bool:
    """Update a feedback row's status. Returns True if a row was updated."""
    eng = conn or get_connection()
    extra = ", addressed_at = CURRENT_TIMESTAMP" if status == "addressed" else ""
    with eng.begin() as c:
        result = c.execute(
            text(f"UPDATE doc_feedback SET status = :status{extra} WHERE id = :id"),
            {"status": status, "id": feedback_id},
        )
    return result.rowcount > 0


def insert_suggestion(
    doc_path: str,
    original_text: str,
    suggested_text: str,
    char_start: int,
    char_end: int,
    context_before: str | None = None,
    context_after: str | None = None,
    conn: Engine | None = None,
) -> int:
    """Insert a tracked-change suggestion. Returns the row ID."""
    eng = conn or get_connection()
    with eng.begin() as c:
        result = c.execute(
            text(
                "INSERT INTO doc_suggestions "
                "(doc_path, original_text, suggested_text, char_start, char_end, "
                "context_before, context_after) "
                "VALUES (:doc_path, :original_text, :suggested_text, :char_start, :char_end, "
                ":context_before, :context_after)"
            ),
            {
                "doc_path": doc_path,
                "original_text": original_text,
                "suggested_text": suggested_text,
                "char_start": char_start,
                "char_end": char_end,
                "context_before": context_before,
                "context_after": context_after,
            },
        )
        return result.lastrowid


def get_suggestions_for_doc(
    doc_path: str,
    status: str | None = None,
    conn: Engine | None = None,
) -> list[dict]:
    """Get suggestion rows for a doc, optionally filtered by status."""
    eng = conn or get_connection()
    with eng.connect() as c:
        if status is not None:
            rows = (
                c.execute(
                    text(
                        "SELECT * FROM doc_suggestions "
                        "WHERE doc_path = :doc_path AND status = :status "
                        "ORDER BY char_start ASC"
                    ),
                    {"doc_path": doc_path, "status": status},
                )
                .mappings()
                .all()
            )
        else:
            rows = (
                c.execute(
                    text(
                        "SELECT * FROM doc_suggestions "
                        "WHERE doc_path = :doc_path ORDER BY char_start ASC"
                    ),
                    {"doc_path": doc_path},
                )
                .mappings()
                .all()
            )
    return [dict(r) for r in rows]


def update_suggestion_status(
    suggestion_id: int,
    status: str,
    conn: Engine | None = None,
) -> bool:
    """Update a suggestion's status. Returns True if updated."""
    eng = conn or get_connection()
    with eng.begin() as c:
        result = c.execute(
            text(
                "UPDATE doc_suggestions SET status = :status, "
                "resolved_at = CURRENT_TIMESTAMP WHERE id = :id"
            ),
            {"status": status, "id": suggestion_id},
        )
    return result.rowcount > 0
