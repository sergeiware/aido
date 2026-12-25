"""Tests for db_sync.py — export/import cross-machine sync via JSONL.

Covers:
- Export appends new rows; re-export is idempotent (no duplicate lines)
- project_root filter: export/import only matching rows
- Import upserts correctly; re-import is idempotent (no duplicate rows)
- JSONL files absent → export/import produce zero counts gracefully
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from aido.db_sync import export_all, import_all
from aido.reflection_db import _ensure_schema


@pytest.fixture
def mem_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _ensure_schema(engine)
    return engine


def _insert_run(engine, run_id: str, project_root: str = "/proj/a") -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT OR IGNORE INTO run_metrics
                (run_id, graph_type, depth, mode, project_root)
                VALUES (:run_id, :graph_type, :depth, :mode, :project_root)"""
            ),
            {
                "run_id": run_id,
                "graph_type": "research",
                "depth": "standard",
                "mode": "dual",
                "project_root": project_root,
            },
        )


def _insert_proposal(engine, run_id: str) -> int:
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """INSERT INTO improvement_proposals
                (run_id, graph_type, parameter, current_value, proposed_value, rationale,
                 severity, risk_tier, status)
                VALUES (:run_id, :gt, :param, :cur, :prop, :rat, :sev, :risk, :status)"""
            ),
            {
                "run_id": run_id,
                "gt": "research",
                "param": "max_loops",
                "cur": "1",
                "prop": "2",
                "rat": "needs more loops",
                "sev": "low",
                "risk": "safe",
                "status": "proposed",
            },
        )
        return result.lastrowid


def _insert_experience(engine, run_id: str) -> int:
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """INSERT INTO experience_bank
                (run_id, graph_type, query_type, query_summary, depth, mode,
                 quality_score, source_count, total_duration_s, total_tokens, success)
                VALUES (:run_id, :gt, :qt, :qs, :depth, :mode,
                        :qs_score, :sc, :td, :tt, :success)"""
            ),
            {
                "run_id": run_id,
                "gt": "research",
                "qt": "technical",
                "qs": "test query",
                "depth": "standard",
                "mode": "dual",
                "qs_score": 0.8,
                "sc": 5,
                "td": 30.0,
                "tt": 1000,
                "success": True,
            },
        )
        return result.lastrowid


def _insert_circuit_breaker(engine, parameter: str = "max_loops") -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT OR IGNORE INTO circuit_breaker
                (parameter, frozen_at, reason, regression_run_id)
                VALUES (:parameter, CURRENT_TIMESTAMP, :reason, :regression_run_id)"""
            ),
            {
                "parameter": parameter,
                "reason": "test regression",
                "regression_run_id": "run-123",
            },
        )


# ---------------------------------------------------------------------------
# Export tests
# ---------------------------------------------------------------------------


class TestExportIdempotency:
    def test_export_run_once_produces_one_line(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        counts = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts["runs"] == 1
        lines = (tmp_path / "data" / "runs.jsonl").read_text().splitlines()
        assert len(lines) == 1

    def test_export_run_twice_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))
        counts2 = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts2["runs"] == 0  # no new rows on second export
        lines = (tmp_path / "data" / "runs.jsonl").read_text().splitlines()
        assert len(lines) == 1

    def test_export_second_run_appends_only_new(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))
        _insert_run(mem_engine, "run-002")
        counts = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts["runs"] == 1
        lines = (tmp_path / "data" / "runs.jsonl").read_text().splitlines()
        assert len(lines) == 2

    def test_export_proposals_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        _insert_proposal(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))
        counts2 = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts2["proposals"] == 0

    def test_export_experience_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        _insert_experience(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))
        counts2 = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts2["experience"] == 0

    def test_export_circuit_breaker_idempotent(self, mem_engine, tmp_path):
        _insert_circuit_breaker(mem_engine)
        export_all(engine=mem_engine, repo_root=str(tmp_path))
        counts2 = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts2["circuit_breaker"] == 0


class TestExportProjectRootFilter:
    def test_export_filters_by_project_root(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-a", project_root="/proj/a")
        _insert_run(mem_engine, "run-b", project_root="/proj/b")
        counts = export_all(engine=mem_engine, project_root="/proj/a", repo_root=str(tmp_path))
        assert counts["runs"] == 1
        lines = (tmp_path / "data" / "runs.jsonl").read_text().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["run_id"] == "run-a"

    def test_export_no_filter_exports_all(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-a", project_root="/proj/a")
        _insert_run(mem_engine, "run-b", project_root="/proj/b")
        counts = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts["runs"] == 2

    def test_export_proposals_filter(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-a", project_root="/proj/a")
        _insert_run(mem_engine, "run-b", project_root="/proj/b")
        _insert_proposal(mem_engine, "run-a")
        _insert_proposal(mem_engine, "run-b")
        counts = export_all(engine=mem_engine, project_root="/proj/a", repo_root=str(tmp_path))
        assert counts["proposals"] == 1

    def test_export_experience_filter(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-a", project_root="/proj/a")
        _insert_run(mem_engine, "run-b", project_root="/proj/b")
        _insert_experience(mem_engine, "run-a")
        _insert_experience(mem_engine, "run-b")
        counts = export_all(engine=mem_engine, project_root="/proj/a", repo_root=str(tmp_path))
        assert counts["experience"] == 1


# ---------------------------------------------------------------------------
# Import tests
# ---------------------------------------------------------------------------


class TestImportIdempotency:
    def test_import_run_upserts_row(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        counts = import_all(engine=dest_engine, repo_root=str(tmp_path))
        assert counts["runs"] == 1
        with dest_engine.connect() as c:
            rows = c.execute(text("SELECT * FROM run_metrics")).mappings().all()
        assert len(rows) == 1
        assert rows[0]["run_id"] == "run-001"

    def test_import_run_twice_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        with dest_engine.connect() as c:
            count = c.execute(text("SELECT COUNT(*) FROM run_metrics")).scalar()
        assert count == 1

    def test_import_proposals_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        _insert_proposal(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        # Must import runs first so foreign key ref exists
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        with dest_engine.connect() as c:
            count = c.execute(text("SELECT COUNT(*) FROM improvement_proposals")).scalar()
        assert count == 1

    def test_import_experience_idempotent(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-001")
        _insert_experience(mem_engine, "run-001")
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        with dest_engine.connect() as c:
            count = c.execute(text("SELECT COUNT(*) FROM experience_bank")).scalar()
        assert count == 1

    def test_import_circuit_breaker_idempotent(self, mem_engine, tmp_path):
        _insert_circuit_breaker(mem_engine)
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        import_all(engine=dest_engine, repo_root=str(tmp_path))
        with dest_engine.connect() as c:
            count = c.execute(text("SELECT COUNT(*) FROM circuit_breaker")).scalar()
        assert count == 1


class TestImportProjectRootFilter:
    def test_import_filters_by_project_root(self, mem_engine, tmp_path):
        _insert_run(mem_engine, "run-a", project_root="/proj/a")
        _insert_run(mem_engine, "run-b", project_root="/proj/b")
        export_all(engine=mem_engine, repo_root=str(tmp_path))

        dest_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        _ensure_schema(dest_engine)
        counts = import_all(engine=dest_engine, project_root="/proj/a", repo_root=str(tmp_path))
        assert counts["runs"] == 1
        with dest_engine.connect() as c:
            rows = c.execute(text("SELECT run_id FROM run_metrics")).mappings().all()
        assert [r["run_id"] for r in rows] == ["run-a"]


class TestImportMissingFiles:
    def test_import_with_no_jsonl_files_returns_zeros(self, mem_engine, tmp_path):
        counts = import_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts == {
            "runs": 0,
            "proposals": 0,
            "experience": 0,
            "circuit_breaker": 0,
            "research_prompts": 0,
        }


class TestExportEmptyTable:
    def test_export_empty_db_returns_zeros(self, mem_engine, tmp_path):
        counts = export_all(engine=mem_engine, repo_root=str(tmp_path))
        assert counts == {
            "runs": 0,
            "proposals": 0,
            "experience": 0,
            "circuit_breaker": 0,
            "research_prompts": 0,
        }
