"""Tests for reflection database operations (SQLAlchemy Core)."""

import pytest
from sqlalchemy import create_engine, text

from aido.reflection import ReflectionChange, RunMetrics
from aido.reflection_db import (
    address_prompt_feedback,
    approve_proposal,
    dismiss_prompt_feedback,
    freeze_parameter,
    get_audit_log,
    get_baseline_stats,
    get_pending_prompt_feedback,
    get_pending_proposals,
    get_recent_runs,
    insert_prompt_feedback,
    insert_run_metrics,
    is_parameter_frozen,
    log_audit_entry,
    reject_proposal,
)


@pytest.fixture
def db():
    """In-memory SQLite engine for testing."""
    from aido.reflection_db import _ensure_schema

    engine = create_engine("sqlite:///:memory:")
    _ensure_schema(engine)
    return engine


@pytest.fixture
def sample_metrics():
    return RunMetrics(
        run_id="run-001",
        graph_type="research",
        depth="deep",
        mode="dual",
        total_duration_s=300.0,
        total_input_tokens=5000,
        total_output_tokens=2000,
        retry_count=3,
        fallback_triggers=1,
        source_count=15,
        loops_completed=2,
    )


class TestInsertAndQueryRunMetrics:
    def test_insert_and_retrieve(self, db, sample_metrics):
        row_id = insert_run_metrics(sample_metrics, conn=db)
        assert row_id > 0

        runs = get_recent_runs("research", conn=db)
        assert len(runs) == 1
        assert runs[0]["run_id"] == "run-001"
        assert runs[0]["depth"] == "deep"
        assert runs[0]["retry_count"] == 3

    def test_insert_multiple_and_limit(self, db):
        for i in range(5):
            insert_run_metrics(
                RunMetrics(
                    run_id=f"run-{i:03d}",
                    graph_type="research",
                    total_duration_s=100.0 + i * 10,
                ),
                conn=db,
            )

        runs = get_recent_runs("research", limit=3, conn=db)
        assert len(runs) == 3
        run_ids = {r["run_id"] for r in runs}
        assert len(run_ids) == 3

    def test_filter_by_graph_type(self, db):
        insert_run_metrics(RunMetrics(run_id="r1", graph_type="research"), conn=db)
        insert_run_metrics(RunMetrics(run_id="r2", graph_type="implement"), conn=db)

        research = get_recent_runs("research", conn=db)
        assert len(research) == 1
        assert research[0]["run_id"] == "r1"

    def test_upsert_on_duplicate_run_id(self, db):
        insert_run_metrics(RunMetrics(run_id="dup", graph_type="research", retry_count=1), conn=db)
        insert_run_metrics(RunMetrics(run_id="dup", graph_type="research", retry_count=5), conn=db)

        runs = get_recent_runs("research", conn=db)
        assert len(runs) == 1
        assert runs[0]["retry_count"] == 5


class TestBaselineStats:
    def test_baseline_with_multiple_runs(self, db):
        for i in range(5):
            insert_run_metrics(
                RunMetrics(
                    run_id=f"run-{i}",
                    graph_type="research",
                    total_duration_s=100.0 + i * 10,
                    retry_count=i,
                ),
                conn=db,
            )

        stats = get_baseline_stats("research", conn=db)
        assert "total_duration_s" in stats
        assert stats["total_duration_s"]["n"] == 5
        assert stats["total_duration_s"]["mean"] == 120.0
        assert stats["retry_count"]["mean"] == 2.0

    def test_baseline_with_one_run(self, db):
        insert_run_metrics(
            RunMetrics(run_id="solo", graph_type="research", total_duration_s=200.0),
            conn=db,
        )
        stats = get_baseline_stats("research", conn=db)
        assert stats["total_duration_s"]["mean"] == 200.0
        assert stats["total_duration_s"]["std"] == 0.0

    def test_baseline_empty(self, db):
        stats = get_baseline_stats("research", conn=db)
        assert stats == {}


class TestAuditLog:
    def test_log_applied_change(self, db):
        insert_run_metrics(RunMetrics(run_id="run-001", graph_type="research"), conn=db)
        change = ReflectionChange(
            parameter="timeouts.synthesis_call_s",
            current_value="1200",
            proposed_value="1800",
            reason="synthesis timed out",
            level="L1",
            tier="T1",
            node_name="synthesis",
            applied=True,
        )
        row_id = log_audit_entry("run-001", "research", change, conn=db)
        assert row_id > 0

        entries = get_audit_log(run_id="run-001", conn=db)
        assert len(entries) == 1
        assert entries[0]["action"] == "micro_apply"
        assert entries[0]["approval_status"] == "auto_approved"
        assert entries[0]["parameter"] == "timeouts.synthesis_call_s"

    def test_log_proposed_change(self, db):
        insert_run_metrics(RunMetrics(run_id="run-001", graph_type="research"), conn=db)
        change = ReflectionChange(
            parameter="models.gemini_research",
            current_value="chain",
            proposed_value="reorder",
            reason="3 fallbacks",
            level="L2",
            tier="T2",
            node_name="gemini_research",
            applied=False,
        )
        log_audit_entry("run-001", "research", change, conn=db)

        entries = get_audit_log(run_id="run-001", conn=db)
        assert entries[0]["action"] == "micro_propose"
        assert entries[0]["approval_status"] == "pending"

    def test_filter_by_level(self, db):
        insert_run_metrics(RunMetrics(run_id="run-001", graph_type="research"), conn=db)
        for level in ("L1", "L2", "L3"):
            log_audit_entry(
                "run-001",
                "research",
                ReflectionChange(
                    parameter=f"p_{level}",
                    current_value="1",
                    proposed_value="2",
                    reason="test",
                    level=level,
                    tier="T1",
                    applied=True,
                ),
                conn=db,
            )

        l2_entries = get_audit_log(level="L2", conn=db)
        assert len(l2_entries) == 1
        assert l2_entries[0]["level"] == "L2"


class TestProposalApproval:
    def test_approve_proposal(self, db):
        insert_run_metrics(RunMetrics(run_id="r1", graph_type="research"), conn=db)
        with db.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO improvement_proposals (run_id, graph_type, parameter, "
                    "current_value, proposed_value, rationale, risk_tier, status) "
                    "VALUES ('r1', 'research', 'timeout', '120', '180', 'slow', 'T2', 'proposed')"
                )
            )

        proposals = get_pending_proposals(conn=db)
        assert len(proposals) == 1

        assert approve_proposal(proposals[0]["id"], conn=db) is True
        assert len(get_pending_proposals(conn=db)) == 0

    def test_reject_proposal(self, db):
        insert_run_metrics(RunMetrics(run_id="r1", graph_type="research"), conn=db)
        with db.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO improvement_proposals (run_id, graph_type, parameter, "
                    "current_value, proposed_value, rationale, risk_tier, status) "
                    "VALUES ('r1', 'research', 'model', 'a', 'b', 'test', 'T3', 'proposed')"
                )
            )

        proposals = get_pending_proposals(conn=db)
        assert reject_proposal(proposals[0]["id"], conn=db) is True
        assert len(get_pending_proposals(conn=db)) == 0

    def test_approve_nonexistent_returns_false(self, db):
        assert approve_proposal(999, conn=db) is False


class TestCircuitBreaker:
    def test_freeze_and_check(self, db):
        insert_run_metrics(RunMetrics(run_id="run-005", graph_type="research"), conn=db)
        assert is_parameter_frozen("timeout_s", conn=db) is False
        freeze_parameter("timeout_s", "regression detected", "run-005", conn=db)
        assert is_parameter_frozen("timeout_s", conn=db) is True

    def test_different_parameters_independent(self, db):
        insert_run_metrics(RunMetrics(run_id="r1", graph_type="research"), conn=db)
        freeze_parameter("timeout_s", "regressed", "r1", conn=db)
        assert is_parameter_frozen("timeout_s", conn=db) is True
        assert is_parameter_frozen("retries", conn=db) is False


class TestPromptFeedback:
    def test_insert_returns_id(self, db):
        row_id = insert_prompt_feedback("run-1", "too verbose", conn=db)
        assert row_id == 1

    def test_insert_with_optional_fields(self, db):
        row_id = insert_prompt_feedback(
            "run-1", "rewrite this", line_start=10, line_end=15, edited_text="new text", conn=db
        )
        with db.connect() as conn:
            rows = (
                conn.execute(text("SELECT * FROM prompt_feedback WHERE id = :id"), {"id": row_id})
                .mappings()
                .all()
            )
        assert len(rows) == 1
        row = dict(rows[0])
        assert row["line_start"] == 10
        assert row["line_end"] == 15
        assert row["edited_text"] == "new text"
        assert row["status"] == "pending"

    def test_insert_without_run_id(self, db):
        row_id = insert_prompt_feedback(None, "general feedback", conn=db)
        with db.connect() as conn:
            row = (
                conn.execute(text("SELECT * FROM prompt_feedback WHERE id = :id"), {"id": row_id})
                .mappings()
                .fetchone()
            )
        assert row["run_id"] is None
        assert row["comment"] == "general feedback"

    def test_get_pending_returns_pending_only(self, db):
        insert_prompt_feedback("r1", "keep this", conn=db)
        fid2 = insert_prompt_feedback("r2", "fix this", conn=db)
        with db.begin() as conn:
            conn.execute(
                text("UPDATE prompt_feedback SET status = 'addressed' WHERE id = :id"),
                {"id": fid2},
            )

        pending = get_pending_prompt_feedback(conn=db)
        assert len(pending) == 1
        assert pending[0]["comment"] == "keep this"

    def test_get_pending_empty(self, db):
        assert get_pending_prompt_feedback(conn=db) == []

    def test_address_marks_addressed(self, db):
        fid = insert_prompt_feedback("r1", "improve prompt", conn=db)
        result = address_prompt_feedback(fid, conn=db)
        assert result is True
        assert len(get_pending_prompt_feedback(conn=db)) == 0

    def test_address_sets_addressed_at(self, db):
        fid = insert_prompt_feedback("r1", "something", conn=db)
        address_prompt_feedback(fid, conn=db)
        with db.connect() as conn:
            row = (
                conn.execute(text("SELECT * FROM prompt_feedback WHERE id = :id"), {"id": fid})
                .mappings()
                .fetchone()
            )
        assert row["addressed_at"] is not None

    def test_address_nonexistent_returns_false(self, db):
        assert address_prompt_feedback(999, conn=db) is False

    def test_dismiss_marks_dismissed(self, db):
        fid = insert_prompt_feedback("r1", "ignore this", conn=db)
        result = dismiss_prompt_feedback(fid, conn=db)
        assert result is True
        assert len(get_pending_prompt_feedback(conn=db)) == 0

    def test_dismiss_nonexistent_returns_false(self, db):
        assert dismiss_prompt_feedback(999, conn=db) is False

    def test_address_already_dismissed_returns_false(self, db):
        fid = insert_prompt_feedback("r1", "test", conn=db)
        dismiss_prompt_feedback(fid, conn=db)
        assert address_prompt_feedback(fid, conn=db) is False

    def test_multiple_pending_ordered_newest_first(self, db):
        insert_prompt_feedback("r1", "first", conn=db)
        insert_prompt_feedback("r2", "second", conn=db)
        insert_prompt_feedback("r3", "third", conn=db)
        pending = get_pending_prompt_feedback(conn=db)
        assert len(pending) == 3
        assert pending[0]["comment"] == "third"
        assert pending[2]["comment"] == "first"


class TestProjectRoot:
    def test_project_root_stored_and_retrieved(self, db):
        m = RunMetrics(
            run_id="proj-r1", graph_type="research", project_root="/home/user/projects/aido"
        )
        insert_run_metrics(m, conn=db)
        runs = get_recent_runs("research", conn=db)
        assert runs[0]["project_root"] == "/home/user/projects/aido"

    def test_project_root_filter_isolates_runs(self, db):
        insert_run_metrics(
            RunMetrics(run_id="a1", graph_type="research", project_root="/projects/aido"), conn=db
        )
        insert_run_metrics(
            RunMetrics(run_id="b1", graph_type="research", project_root="/projects/other"), conn=db
        )
        insert_run_metrics(RunMetrics(run_id="c1", graph_type="research"), conn=db)

        aido_runs = get_recent_runs("research", project_root="/projects/aido", conn=db)
        assert len(aido_runs) == 1
        assert aido_runs[0]["run_id"] == "a1"

    def test_no_project_root_filter_returns_all(self, db):
        insert_run_metrics(
            RunMetrics(run_id="a2", graph_type="research", project_root="/projects/aido"), conn=db
        )
        insert_run_metrics(
            RunMetrics(run_id="b2", graph_type="research", project_root="/projects/other"), conn=db
        )
        all_runs = get_recent_runs("research", conn=db)
        assert len(all_runs) == 2
