"""Tests for Reflection Phase 3 — cross-session learning + full governance."""

import json

import pytest
from sqlalchemy import create_engine, text

from aido.reflection import (
    ReflectionChange,
    RunMetrics,
)
from aido.reflection_db import (
    _ensure_schema,
    insert_proposal,
    insert_run_metrics,
    is_parameter_frozen,
)


@pytest.fixture
def db():
    """In-memory SQLite engine for testing."""
    engine = create_engine("sqlite:///:memory:")
    _ensure_schema(engine)
    return engine


# ---------------------------------------------------------------------------
# Task 1 — Experience Bank Persistence
# ---------------------------------------------------------------------------


class TestInsertExperience:
    def test_insert_experience(self, db):
        """Insert a run outcome and retrieve it."""
        from aido.reflection_db import get_similar_experiences, insert_experience

        row_id = insert_experience(
            run_id="run-100",
            graph_type="research",
            query_summary="LLM context window management",
            depth="deep",
            mode="dual",
            model_chain=["gemini-3-flash", "claude-haiku-4-5"],
            quality_score=0.85,
            source_count=42,
            total_duration_s=600.0,
            total_tokens=50000,
            success=True,
            conn=db,
        )
        assert row_id > 0

        experiences = get_similar_experiences("research", depth="deep", limit=10, conn=db)
        assert len(experiences) == 1
        assert experiences[0]["run_id"] == "run-100"
        assert experiences[0]["quality_score"] == 0.85
        assert experiences[0]["success"] == 1  # SQLite stores bool as int

    def test_get_similar_experiences_filters_graph_type(self, db):
        """Only returns experiences matching the requested graph type."""
        from aido.reflection_db import get_similar_experiences, insert_experience

        insert_experience(
            run_id="r1",
            graph_type="research",
            query_summary="topic A",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.8,
            source_count=10,
            total_duration_s=100.0,
            total_tokens=1000,
            success=True,
            conn=db,
        )
        insert_experience(
            run_id="r2",
            graph_type="implement",
            query_summary="topic B",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.7,
            source_count=5,
            total_duration_s=200.0,
            total_tokens=2000,
            success=True,
            conn=db,
        )

        results = get_similar_experiences("research", conn=db)
        assert len(results) == 1
        assert results[0]["graph_type"] == "research"


# ---------------------------------------------------------------------------
# Task 2 — FTS5 Index
# ---------------------------------------------------------------------------


class TestSearchExperiencesFTS5:
    def test_search_experiences_fts5(self, db):
        """FTS5 text search returns matching entries."""
        from aido.reflection_db import insert_experience, search_experiences

        insert_experience(
            run_id="r1",
            graph_type="research",
            query_summary="WebSocket real-time streaming architecture",
            depth="deep",
            mode="dual",
            model_chain=[],
            quality_score=0.9,
            source_count=30,
            total_duration_s=500.0,
            total_tokens=40000,
            success=True,
            conn=db,
        )
        insert_experience(
            run_id="r2",
            graph_type="research",
            query_summary="Ebbinghaus forgetting curve memory decay",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.7,
            source_count=15,
            total_duration_s=200.0,
            total_tokens=20000,
            success=True,
            conn=db,
        )

        results = search_experiences("WebSocket", conn=db)
        assert len(results) == 1
        assert results[0]["run_id"] == "r1"

    def test_search_experiences_by_graph_type(self, db):
        """FTS5 search filtered by graph type."""
        from aido.reflection_db import insert_experience, search_experiences

        insert_experience(
            run_id="r1",
            graph_type="research",
            query_summary="machine learning training pipeline",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.8,
            source_count=10,
            total_duration_s=100.0,
            total_tokens=5000,
            success=True,
            conn=db,
        )
        insert_experience(
            run_id="r2",
            graph_type="implement",
            query_summary="machine learning inference optimization",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.7,
            source_count=5,
            total_duration_s=80.0,
            total_tokens=3000,
            success=True,
            conn=db,
        )

        results = search_experiences("machine learning", graph_type="research", conn=db)
        assert len(results) == 1
        assert results[0]["graph_type"] == "research"


# ---------------------------------------------------------------------------
# Task 3 — Outcome Tracking
# ---------------------------------------------------------------------------


class TestRecordOutcome:
    def test_record_outcome_improved(self, db):
        """Outcome 'improved' recorded correctly on a proposal."""
        from aido.reflection_db import record_outcome

        pid = insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="timeouts.claude_call_s",
            current_value="120",
            proposed_value="180",
            rationale="bump",
            risk_tier="T1",
            severity="medium",
            conn=db,
        )
        with db.begin() as c:
            c.execute(
                text(
                    "UPDATE improvement_proposals SET status = 'applied', "
                    "applied_at = CURRENT_TIMESTAMP WHERE id = :id"
                ),
                {"id": pid},
            )

        record_outcome(pid, "improved", evidence="retry_count dropped from 5 to 1", conn=db)

        with db.connect() as c:
            row = (
                c.execute(
                    text(
                        "SELECT outcome_metrics_json, regression_detected "
                        "FROM improvement_proposals WHERE id = :id"
                    ),
                    {"id": pid},
                )
                .mappings()
                .fetchone()
            )
        assert row is not None
        assert row["outcome_metrics_json"] is not None
        data = json.loads(row["outcome_metrics_json"])
        assert data["outcome"] == "improved"
        assert row["regression_detected"] == 0

    def test_record_outcome_regressed_triggers_circuit_breaker(self, db):
        """Recording a 'regressed' outcome freezes the parameter."""
        from aido.reflection_db import record_outcome

        pid = insert_proposal(
            run_id="r1",
            graph_type="research",
            parameter="timeouts.synthesis_call_s",
            current_value="1200",
            proposed_value="1800",
            rationale="bump",
            risk_tier="T1",
            severity="medium",
            conn=db,
        )
        with db.begin() as c:
            c.execute(
                text(
                    "UPDATE improvement_proposals SET status = 'applied', "
                    "applied_at = CURRENT_TIMESTAMP WHERE id = :id"
                ),
                {"id": pid},
            )

        record_outcome(pid, "regressed", evidence="duration increased 50%", conn=db)

        assert is_parameter_frozen("timeouts.synthesis_call_s", conn=db) is True

    def test_outcome_check_in_l4(self, db):
        """L4 reflection triggers outcome_check for past proposals."""

        # Create an applied proposal from 4 runs ago
        pid = insert_proposal(
            run_id="old-run",
            graph_type="research",
            parameter="timeouts.claude_call_s",
            current_value="120",
            proposed_value="180",
            rationale="bump",
            risk_tier="T1",
            severity="medium",
            conn=db,
        )
        with db.begin() as c:
            c.execute(
                text(
                    "UPDATE improvement_proposals SET status = 'applied', "
                    "applied_at = datetime('now', '-1 hour') WHERE id = :id"
                ),
                {"id": pid},
            )

        # Insert enough runs to exceed observation window (3)
        for i in range(4):
            insert_run_metrics(
                RunMetrics(
                    run_id=f"after-{i}",
                    graph_type="research",
                    total_duration_s=100.0,
                    retry_count=1,
                ),
                conn=db,
            )

        # The outcome_check function should find this proposal
        from aido.reflection_db import outcome_check

        checked = outcome_check("research", conn=db)
        assert len(checked) >= 1
        assert checked[0]["proposal_id"] == pid


# ---------------------------------------------------------------------------
# Task 4 — Episodic to Semantic Promotion
# ---------------------------------------------------------------------------


class TestPromotionCheck:
    def test_promotion_check_3_successes(self, db):
        """Pattern promoted after 3 improved outcomes on same parameter."""
        from aido.reflection_db import check_promotions, record_outcome

        # Create 3 applied proposals for the same parameter, all improved
        for i in range(3):
            pid = insert_proposal(
                run_id=f"r-{i}",
                graph_type="research",
                parameter="timeouts.synthesis_call_s",
                current_value=str(1200 + i * 100),
                proposed_value=str(1300 + i * 100),
                rationale="bump",
                risk_tier="T1",
                severity="medium",
                conn=db,
            )
            with db.begin() as c:
                c.execute(
                    text(
                        "UPDATE improvement_proposals SET status = 'applied', "
                        "applied_at = CURRENT_TIMESTAMP WHERE id = :id"
                    ),
                    {"id": pid},
                )
            record_outcome(pid, "improved", conn=db)

        promotions = check_promotions("research", conn=db)
        assert len(promotions) >= 1
        assert promotions[0]["parameter"] == "timeouts.synthesis_call_s"

    def test_promotion_not_promoted_with_regression(self, db):
        """No promotion if recent regression on the parameter."""
        from aido.reflection_db import check_promotions, record_outcome

        # 2 improved, then 1 regressed
        for i in range(2):
            pid = insert_proposal(
                run_id=f"r-{i}",
                graph_type="research",
                parameter="timeouts.synthesis_call_s",
                current_value="1200",
                proposed_value="1800",
                rationale="bump",
                risk_tier="T1",
                severity="medium",
                conn=db,
            )
            with db.begin() as c:
                c.execute(
                    text(
                        "UPDATE improvement_proposals SET status = 'applied', "
                        "applied_at = CURRENT_TIMESTAMP WHERE id = :id"
                    ),
                    {"id": pid},
                )
            record_outcome(pid, "improved", conn=db)

        # Third one regressed
        pid = insert_proposal(
            run_id="r-2",
            graph_type="research",
            parameter="timeouts.synthesis_call_s",
            current_value="1200",
            proposed_value="1800",
            rationale="bump",
            risk_tier="T1",
            severity="medium",
            conn=db,
        )
        with db.begin() as c:
            c.execute(
                text(
                    "UPDATE improvement_proposals SET status = 'applied', "
                    "applied_at = CURRENT_TIMESTAMP WHERE id = :id"
                ),
                {"id": pid},
            )
        record_outcome(pid, "regressed", conn=db)

        promotions = check_promotions("research", conn=db)
        assert len(promotions) == 0


# ---------------------------------------------------------------------------
# Task 5 — Ebbinghaus Decay
# ---------------------------------------------------------------------------


class TestEbbinghausDecay:
    def test_decay_old_experiences(self, db):
        """Entries older than max_age with low strength are soft-deleted."""
        from aido.reflection_db import decay_experiences, insert_experience

        # Insert an old experience with low retrieval strength
        row_id = insert_experience(
            run_id="old-run",
            graph_type="research",
            query_summary="ancient topic",
            depth="quick",
            mode="solo",
            model_chain=[],
            quality_score=0.5,
            source_count=3,
            total_duration_s=50.0,
            total_tokens=1000,
            success=True,
            conn=db,
        )
        # Manually age it: set created_at and last_accessed to 60 days ago
        with db.begin() as c:
            c.execute(
                text(
                    "UPDATE experience_bank SET created_at = datetime('now', '-60 days'), "
                    "last_accessed = datetime('now', '-60 days'), retrieval_strength = 0.1 "
                    "WHERE id = :id"
                ),
                {"id": row_id},
            )

        decayed = decay_experiences(max_age_days=30, decay_threshold=0.3, conn=db)
        assert decayed == 1

        # Verify soft delete — retrieval_strength should be 0
        with db.connect() as c:
            row = (
                c.execute(
                    text("SELECT retrieval_strength FROM experience_bank WHERE id = :id"),
                    {"id": row_id},
                )
                .mappings()
                .fetchone()
            )
        assert row["retrieval_strength"] == 0.0

    def test_decay_preserves_recent(self, db):
        """Recent entries are not decayed regardless of strength."""
        from aido.reflection_db import decay_experiences, insert_experience

        insert_experience(
            run_id="recent-run",
            graph_type="research",
            query_summary="fresh topic",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.9,
            source_count=20,
            total_duration_s=300.0,
            total_tokens=10000,
            success=True,
            conn=db,
        )

        decayed = decay_experiences(max_age_days=30, decay_threshold=0.3, conn=db)
        assert decayed == 0

    def test_retrieval_bumps_strength(self, db):
        """Accessing an experience updates last_accessed and retrieval_strength."""
        from aido.reflection_db import get_similar_experiences, insert_experience

        row_id = insert_experience(
            run_id="bump-test",
            graph_type="research",
            query_summary="retrieval test topic",
            depth="normal",
            mode="solo",
            model_chain=[],
            quality_score=0.8,
            source_count=10,
            total_duration_s=100.0,
            total_tokens=5000,
            success=True,
            conn=db,
        )
        # Lower the strength manually
        with db.begin() as c:
            c.execute(
                text("UPDATE experience_bank SET retrieval_strength = 0.5 WHERE id = :id"),
                {"id": row_id},
            )

        # Access via get_similar_experiences
        results = get_similar_experiences("research", conn=db)
        assert len(results) == 1

        # Check that strength was bumped
        with db.connect() as c:
            row = (
                c.execute(
                    text("SELECT retrieval_strength FROM experience_bank WHERE id = :id"),
                    {"id": row_id},
                )
                .mappings()
                .fetchone()
            )
        assert row["retrieval_strength"] > 0.5


# ---------------------------------------------------------------------------
# Task 6 — CLI Commands
# ---------------------------------------------------------------------------


class TestCLIReflectExperience:
    def test_cli_reflect_experience(self, db):
        """Experience subcommand lists entries."""
        from aido.reflection import _format_experience_bank
        from aido.reflection_db import insert_experience

        insert_experience(
            run_id="r1",
            graph_type="research",
            query_summary="test topic",
            depth="deep",
            mode="dual",
            model_chain=["flash"],
            quality_score=0.9,
            source_count=25,
            total_duration_s=400.0,
            total_tokens=30000,
            success=True,
            conn=db,
        )

        from aido.reflection_db import get_similar_experiences

        entries = get_similar_experiences("research", conn=db)
        output = _format_experience_bank(entries)
        assert "test topic" in output
        assert "research" in output


class TestCLIReflectHistory:
    def test_cli_reflect_history(self, db):
        """History subcommand lists run metrics."""
        from aido.reflection import _format_run_history

        insert_run_metrics(
            RunMetrics(
                run_id="hist-1",
                graph_type="research",
                depth="deep",
                mode="dual",
                total_duration_s=500.0,
                retry_count=2,
            ),
            conn=db,
        )

        from aido.reflection_db import get_recent_runs

        runs = get_recent_runs("research", conn=db)
        output = _format_run_history(runs)
        assert "hist-1" in output
        assert "research" in output


class TestCLIReflectReview:
    def test_cli_reflect_review(self, db):
        """Review subcommand shows changes for a specific run."""
        from aido.reflection import _format_run_review
        from aido.reflection_db import get_audit_log, log_audit_entry

        change = ReflectionChange(
            parameter="timeouts.synthesis_call_s",
            current_value="1200",
            proposed_value="1800",
            reason="synthesis timed out",
            level="L3",
            tier="T1",
            node_name="synthesis",
            applied=True,
        )
        log_audit_entry("review-run", "research", change, conn=db)

        entries = get_audit_log(run_id="review-run", conn=db)
        output = _format_run_review("review-run", entries)
        assert "review-run" in output
        assert "synthesis_call_s" in output
