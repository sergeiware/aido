"""Tests for aido.queue — Postgres-backed research run queue (TASK-0 T-03).

The queue lives in the aido.queue_items table (was ~/.aido/queue/*.yaml). These run
on the hermetic SQLite engine each test gets (get_engine() runs Alembic init_schema);
SKIP LOCKED claiming is Postgres-only and is exercised at the live layer, not here.
"""

from aido.queue import (
    _claim_next,
    _complete,
    _slugify,
    add,
    clean,
    list_active,
    list_completed,
    list_pending,
    remove,
)


class TestAdd:
    def test_returns_spec_dict(self):
        spec = add("Research AI testing", depth="thorough")
        assert spec["prompt"] == "Research AI testing"
        assert spec["depth"] == "thorough"
        assert spec["status"] == "pending"
        assert spec["id"] == 1

    def test_sequential_ids(self):
        add("First topic")
        add("Second topic")
        pending = list_pending()
        assert pending[0]["id"] == 1
        assert pending[1]["id"] == 2

    def test_optional_config_and_output(self):
        add("Topic", config="custom.yaml", output="/tmp/out.md")
        spec = list_pending()[0]
        assert spec["config"] == "custom.yaml"
        assert spec["output"] == "/tmp/out.md"


class TestSlugify:
    def test_slugifies_text(self):
        assert _slugify("My Research Topic") == "my-research-topic"


class TestListPending:
    def test_empty_queue(self):
        assert list_pending() == []

    def test_returns_added_runs(self):
        add("Topic A", depth="quick")
        add("Topic B", depth="normal")
        pending = list_pending()
        assert len(pending) == 2
        assert pending[0]["prompt"] == "Topic A"
        assert pending[1]["prompt"] == "Topic B"


class TestRemove:
    def test_removes_pending_run(self):
        add("Topic to remove")
        assert remove(1) is True
        assert list_pending() == []

    def test_returns_false_for_missing(self):
        assert remove(999) is False


class TestClaimAndComplete:
    """The claim → complete lifecycle (SKIP LOCKED path on Postgres; plain on SQLite)."""

    def test_claim_moves_pending_to_active(self):
        add("Topic A")
        add("Topic B")
        claimed = _claim_next()
        assert claimed["id"] == 1  # lowest run_id first
        assert claimed["status"] == "active"
        assert [r["id"] for r in list_active()] == [1]
        assert [r["id"] for r in list_pending()] == [2]

    def test_claim_returns_none_when_empty(self):
        assert _claim_next() is None

    def test_complete_marks_terminal(self):
        add("Topic A")
        _claim_next()
        _complete(1, success=True, duration_s=12.3)
        assert list_active() == []
        done = list_completed()
        assert len(done) == 1
        assert done[0]["status"] == "completed"
        assert done[0]["duration_s"] == 12.3

    def test_failed_run_is_completed_row_with_failed_spec(self):
        add("Topic A")
        _claim_next()
        _complete(1, success=False, duration_s=5.0)
        done = list_completed()
        assert len(done) == 1  # terminal row status='completed'
        assert done[0]["status"] == "failed"  # actual outcome in the spec


class TestClean:
    def test_cleans_completed(self):
        add("A")
        add("B")
        for _ in range(2):
            _claim_next()
        _complete(1, success=True, duration_s=1.0)
        _complete(2, success=False, duration_s=1.0)
        assert clean() == 2
        assert list_completed() == []


class TestListActive:
    def test_empty_when_nothing_active(self):
        assert list_active() == []


class TestListCompleted:
    def test_empty_when_nothing_completed(self):
        assert list_completed() == []
