"""Integration tests for `aido next` — Phase 3I.

Verifies that pending doc_feedback rows are printed to stdout in the expected
format and that empty queues produce no output.
"""

import argparse
from io import StringIO
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aido.cli import cmd_next
from aido.editor.db import get_feedback_for_doc, insert_feedback, update_feedback_status
from aido.reflection_db import _ensure_schema


@pytest.fixture
def test_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _ensure_schema(engine)
    return engine


@pytest.fixture
def next_args():
    return argparse.Namespace()


def run_cmd_next(test_db):
    """Run cmd_next with patched DB connection and capture stdout."""
    buf = StringIO()
    with patch("aido.editor.db.get_connection", return_value=test_db), patch("sys.stdout", buf):
        cmd_next(argparse.Namespace())
    return buf.getvalue()


class TestCmdNextEmpty:
    def test_no_output_when_queue_empty(self, test_db):
        output = run_cmd_next(test_db)
        assert output == ""


class TestCmdNextWithRows:
    def test_pending_row_appears_in_output(self, test_db):
        insert_feedback("docs/designs/foo.md", "Please clarify this section.", conn=test_db)
        output = run_cmd_next(test_db)
        assert "docs/designs/foo.md" in output
        assert "Please clarify this section." in output

    def test_line_range_shown_when_present(self, test_db):
        insert_feedback("docs/a.md", "fix me", line_start=5, line_end=10, conn=test_db)
        output = run_cmd_next(test_db)
        assert "line 5–10:" in output

    def test_general_label_when_no_line_range(self, test_db):
        insert_feedback("docs/b.md", "global comment", conn=test_db)
        output = run_cmd_next(test_db)
        assert "general:" in output

    def test_output_format_per_row(self, test_db):
        insert_feedback("docs/c.md", "review this", line_start=3, conn=test_db)
        output = run_cmd_next(test_db)
        # Must follow [doc_path] loc: comment pattern
        assert output.strip().startswith("[docs/c.md]")

    def test_multiple_rows_all_printed(self, test_db):
        insert_feedback("docs/a.md", "comment A", conn=test_db)
        insert_feedback("docs/b.md", "comment B", conn=test_db)
        output = run_cmd_next(test_db)
        assert "comment A" in output
        assert "comment B" in output

    def test_addressed_rows_excluded(self, test_db):
        insert_feedback("docs/a.md", "addressed comment", conn=test_db)
        row_id = get_feedback_for_doc("docs/a.md", conn=test_db)[0]["id"]
        update_feedback_status(row_id, "addressed", conn=test_db)
        output = run_cmd_next(test_db)
        assert "addressed comment" not in output

    def test_rows_sorted_by_created_at(self, test_db):
        insert_feedback("docs/first.md", "first", conn=test_db)
        insert_feedback("docs/second.md", "second", conn=test_db)
        output = run_cmd_next(test_db)
        lines = [ln for ln in output.splitlines() if ln.strip()]
        assert "first" in lines[0]
        assert "second" in lines[1]
