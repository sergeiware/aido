"""Tests for aido.editor.db query helpers — doc_feedback and doc_suggestions tables."""

import pytest
from sqlalchemy import create_engine

from aido.editor.db import (
    get_all_pending_feedback,
    get_feedback_for_doc,
    get_suggestions_for_doc,
    insert_feedback,
    insert_suggestion,
    update_feedback_status,
    update_suggestion_status,
)
from aido.reflection_db import _ensure_schema


@pytest.fixture
def db():
    """In-memory SQLite engine with full schema."""
    engine = create_engine("sqlite:///:memory:")
    _ensure_schema(engine)
    return engine


DOC = "docs/designs/aido-editor.md"
OTHER_DOC = "docs/designs/other.md"


# ---------------------------------------------------------------------------
# doc_feedback
# ---------------------------------------------------------------------------


class TestInsertFeedback:
    def test_returns_row_id(self, db):
        row_id = insert_feedback(DOC, "Looks good", conn=db)
        assert row_id > 0

    def test_with_line_range(self, db):
        insert_feedback(DOC, "Fix this", line_start=10, line_end=15, conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert rows[0]["line_start"] == 10
        assert rows[0]["line_end"] == 15

    def test_general_feedback_no_line_range(self, db):
        insert_feedback(DOC, "General comment", conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert rows[0]["line_start"] is None
        assert rows[0]["line_end"] is None

    def test_default_status_is_pending(self, db):
        insert_feedback(DOC, "Pending item", conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert rows[0]["status"] == "pending"

    def test_with_edited_text(self, db):
        insert_feedback(DOC, "Changed wording", edited_text="New wording here", conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert rows[0]["edited_text"] == "New wording here"


class TestGetFeedbackForDoc:
    def test_returns_only_matching_doc(self, db):
        insert_feedback(DOC, "For target doc", conn=db)
        insert_feedback(OTHER_DOC, "For other doc", conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert len(rows) == 1
        assert rows[0]["doc_path"] == DOC

    def test_filter_by_status(self, db):
        insert_feedback(DOC, "Pending", conn=db)
        insert_feedback(DOC, "Addressed", conn=db)
        feedback_id = get_feedback_for_doc(DOC, conn=db)[1]["id"]
        update_feedback_status(feedback_id, "addressed", conn=db)

        pending = get_feedback_for_doc(DOC, status="pending", conn=db)
        assert len(pending) == 1
        assert pending[0]["comment"] == "Pending"

    def test_empty_for_unknown_doc(self, db):
        assert get_feedback_for_doc("nonexistent.md", conn=db) == []

    def test_ordered_by_created_at_asc(self, db):
        insert_feedback(DOC, "First", conn=db)
        insert_feedback(DOC, "Second", conn=db)
        rows = get_feedback_for_doc(DOC, conn=db)
        assert rows[0]["comment"] == "First"
        assert rows[1]["comment"] == "Second"


class TestGetAllPendingFeedback:
    def test_returns_all_pending_across_docs(self, db):
        insert_feedback(DOC, "A", conn=db)
        insert_feedback(OTHER_DOC, "B", conn=db)
        rows = get_all_pending_feedback(conn=db)
        assert len(rows) == 2

    def test_excludes_addressed(self, db):
        insert_feedback(DOC, "Will be addressed", conn=db)
        feedback_id = get_all_pending_feedback(conn=db)[0]["id"]
        update_feedback_status(feedback_id, "addressed", conn=db)
        assert get_all_pending_feedback(conn=db) == []

    def test_excludes_dismissed(self, db):
        insert_feedback(DOC, "Will be dismissed", conn=db)
        feedback_id = get_all_pending_feedback(conn=db)[0]["id"]
        update_feedback_status(feedback_id, "dismissed", conn=db)
        assert get_all_pending_feedback(conn=db) == []


class TestUpdateFeedbackStatus:
    def test_addressed_returns_true(self, db):
        insert_feedback(DOC, "To address", conn=db)
        feedback_id = get_feedback_for_doc(DOC, conn=db)[0]["id"]
        assert update_feedback_status(feedback_id, "addressed", conn=db) is True

    def test_dismissed_returns_true(self, db):
        insert_feedback(DOC, "To dismiss", conn=db)
        feedback_id = get_feedback_for_doc(DOC, conn=db)[0]["id"]
        assert update_feedback_status(feedback_id, "dismissed", conn=db) is True

    def test_nonexistent_returns_false(self, db):
        assert update_feedback_status(9999, "addressed", conn=db) is False

    def test_addressed_sets_addressed_at(self, db):
        insert_feedback(DOC, "Check timestamp", conn=db)
        feedback_id = get_feedback_for_doc(DOC, conn=db)[0]["id"]
        update_feedback_status(feedback_id, "addressed", conn=db)
        row = get_feedback_for_doc(DOC, conn=db)[0]
        assert row["addressed_at"] is not None

    def test_dismissed_does_not_set_addressed_at(self, db):
        insert_feedback(DOC, "Dismissed only", conn=db)
        feedback_id = get_feedback_for_doc(DOC, conn=db)[0]["id"]
        update_feedback_status(feedback_id, "dismissed", conn=db)
        row = get_feedback_for_doc(DOC, conn=db)[0]
        assert row["addressed_at"] is None


# ---------------------------------------------------------------------------
# doc_suggestions
# ---------------------------------------------------------------------------


class TestInsertSuggestion:
    def test_returns_row_id(self, db):
        row_id = insert_suggestion(DOC, "old text", "new text", 10, 18, conn=db)
        assert row_id > 0

    def test_default_status_is_pending(self, db):
        insert_suggestion(DOC, "old", "new", 0, 3, conn=db)
        rows = get_suggestions_for_doc(DOC, conn=db)
        assert rows[0]["status"] == "pending"

    def test_with_context(self, db):
        insert_suggestion(
            DOC, "foo", "bar", 5, 8, context_before="pre", context_after="post", conn=db
        )
        rows = get_suggestions_for_doc(DOC, conn=db)
        assert rows[0]["context_before"] == "pre"
        assert rows[0]["context_after"] == "post"

    def test_without_context(self, db):
        insert_suggestion(DOC, "foo", "bar", 5, 8, conn=db)
        rows = get_suggestions_for_doc(DOC, conn=db)
        assert rows[0]["context_before"] is None
        assert rows[0]["context_after"] is None


class TestGetSuggestionsForDoc:
    def test_returns_only_matching_doc(self, db):
        insert_suggestion(DOC, "a", "b", 0, 1, conn=db)
        insert_suggestion(OTHER_DOC, "c", "d", 0, 1, conn=db)
        rows = get_suggestions_for_doc(DOC, conn=db)
        assert len(rows) == 1
        assert rows[0]["doc_path"] == DOC

    def test_filter_by_status(self, db):
        insert_suggestion(DOC, "a", "b", 0, 1, conn=db)
        insert_suggestion(DOC, "c", "d", 2, 3, conn=db)
        suggestion_id = get_suggestions_for_doc(DOC, conn=db)[0]["id"]
        update_suggestion_status(suggestion_id, "accepted", conn=db)

        pending = get_suggestions_for_doc(DOC, status="pending", conn=db)
        assert len(pending) == 1

    def test_ordered_by_char_start_asc(self, db):
        insert_suggestion(DOC, "b", "B", 20, 21, conn=db)
        insert_suggestion(DOC, "a", "A", 5, 6, conn=db)
        rows = get_suggestions_for_doc(DOC, conn=db)
        assert rows[0]["char_start"] == 5
        assert rows[1]["char_start"] == 20

    def test_empty_for_unknown_doc(self, db):
        assert get_suggestions_for_doc("unknown.md", conn=db) == []


class TestUpdateSuggestionStatus:
    def test_accepted_returns_true(self, db):
        insert_suggestion(DOC, "old", "new", 0, 3, conn=db)
        suggestion_id = get_suggestions_for_doc(DOC, conn=db)[0]["id"]
        assert update_suggestion_status(suggestion_id, "accepted", conn=db) is True

    def test_rejected_returns_true(self, db):
        insert_suggestion(DOC, "old", "new", 0, 3, conn=db)
        suggestion_id = get_suggestions_for_doc(DOC, conn=db)[0]["id"]
        assert update_suggestion_status(suggestion_id, "rejected", conn=db) is True

    def test_nonexistent_returns_false(self, db):
        assert update_suggestion_status(9999, "accepted", conn=db) is False

    def test_sets_resolved_at(self, db):
        insert_suggestion(DOC, "old", "new", 0, 3, conn=db)
        suggestion_id = get_suggestions_for_doc(DOC, conn=db)[0]["id"]
        update_suggestion_status(suggestion_id, "accepted", conn=db)
        row = get_suggestions_for_doc(DOC, conn=db)[0]
        assert row["resolved_at"] is not None
