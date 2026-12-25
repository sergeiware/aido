"""Export/import logic for cross-machine DB sync via git-tracked JSONL files.

Export: dumps run_metrics, improvement_proposals, experience_bank,
circuit_breaker, and research_prompts to data/*.jsonl (append-only;
deduplication by primary key).

Import: reads those JSONL files and upserts into the local DB. Idempotent —
re-running produces no duplicate rows.

Sync flow:
  Machine A: aido db export && git add data/ && git commit -m "db sync" && git push
  Machine B: git pull && aido db import
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from aido.reflection_db import get_engine

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _data_dir(repo_root: str | None = None) -> Path:
    root = repo_root or os.environ.get("AIDO_PROJECT_ROOT") or os.getcwd()
    return Path(root) / "data"


def _read_existing_ids(path: Path, id_field: str) -> set[str]:
    """Return the set of id_field values already in the JSONL file."""
    if not path.exists():
        return set()
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            val = json.loads(stripped).get(id_field)
            if val is not None:
                ids.add(str(val))
        except (json.JSONDecodeError, AttributeError):
            pass
    return ids


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


def _read_jsonl(path: Path, project_root: str | None = None) -> list[dict]:
    """Read all records from a JSONL file, optionally filtering by project_root."""
    if not path.exists():
        return []
    rows: list[dict] = []
    skipped = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            rec = json.loads(stripped)
            if project_root and rec.get("project_root") != project_root:
                continue
            rows.append(rec)
        except json.JSONDecodeError as exc:
            skipped += 1
            logging.getLogger(__name__).warning(
                "db_sync skipped damaged JSONL row %s:%d: %s",
                path,
                lineno,
                exc,
            )
    if skipped:
        logging.getLogger(__name__).warning(
            "db_sync skipped %d damaged JSONL row(s) in %s",
            skipped,
            path,
        )
    return rows


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def export_all(
    engine: Engine | None = None,
    project_root: str | None = None,
    repo_root: str | None = None,
) -> dict[str, int]:
    """Export all eligible tables to data/*.jsonl. Returns new-row counts per table."""
    eng = engine or get_engine()
    data = _data_dir(repo_root)
    return {
        "runs": _export_runs(eng, data, project_root),
        "proposals": _export_proposals(eng, data, project_root),
        "experience": _export_experience(eng, data, project_root),
        "circuit_breaker": _export_circuit_breaker(eng, data),
        "research_prompts": _export_research_prompts(eng, data),
    }


def _export_runs(engine: Engine, data_dir: Path, project_root: str | None) -> int:
    path = data_dir / "runs.jsonl"
    existing = _read_existing_ids(path, "run_id")
    query = "SELECT * FROM run_metrics"
    params: dict = {}
    if project_root:
        query += " WHERE project_root = :pr"
        params["pr"] = project_root
    with engine.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()
    new_rows = [dict(r) for r in rows if str(r["run_id"]) not in existing]
    _append_jsonl(path, new_rows)
    return len(new_rows)


def _export_proposals(engine: Engine, data_dir: Path, project_root: str | None) -> int:
    path = data_dir / "proposals.jsonl"
    existing = _read_existing_ids(path, "id")
    if project_root:
        query = (
            "SELECT p.*, rm.project_root FROM improvement_proposals p "
            "JOIN run_metrics rm ON p.run_id = rm.run_id "
            "WHERE rm.project_root = :pr"
        )
        params: dict = {"pr": project_root}
    else:
        query = (
            "SELECT p.*, rm.project_root FROM improvement_proposals p "
            "LEFT JOIN run_metrics rm ON p.run_id = rm.run_id"
        )
        params = {}
    with engine.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()
    new_rows = [dict(r) for r in rows if str(r["id"]) not in existing]
    _append_jsonl(path, new_rows)
    return len(new_rows)


def _export_experience(engine: Engine, data_dir: Path, project_root: str | None) -> int:
    path = data_dir / "experience.jsonl"
    existing = _read_existing_ids(path, "id")
    if project_root:
        query = (
            "SELECT e.*, rm.project_root FROM experience_bank e "
            "JOIN run_metrics rm ON e.run_id = rm.run_id "
            "WHERE rm.project_root = :pr"
        )
        params: dict = {"pr": project_root}
    else:
        query = (
            "SELECT e.*, rm.project_root FROM experience_bank e "
            "LEFT JOIN run_metrics rm ON e.run_id = rm.run_id"
        )
        params = {}
    with engine.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()
    new_rows = [dict(r) for r in rows if str(r["id"]) not in existing]
    _append_jsonl(path, new_rows)
    return len(new_rows)


def _export_circuit_breaker(engine: Engine, data_dir: Path) -> int:
    path = data_dir / "circuit_breaker.jsonl"
    existing = _read_existing_ids(path, "parameter")
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT * FROM circuit_breaker")).mappings().all()
    new_rows = [dict(r) for r in rows if r["parameter"] not in existing]
    _append_jsonl(path, new_rows)
    return len(new_rows)


def _export_research_prompts(engine: Engine, data_dir: Path) -> int:
    # research_prompts is an platform integration (Postgres) table — not part of the local
    # reflection/usage schema. On a DB without it there is nothing to export;
    # skip gracefully rather than aborting the whole export_all.
    if not inspect(engine).has_table("research_prompts"):
        return 0
    path = data_dir / "research_prompts.jsonl"
    existing = _read_existing_ids(path, "id")
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT * FROM research_prompts")).mappings().all()
    new_rows = [dict(r) for r in rows if str(r["id"]) not in existing]
    _append_jsonl(path, new_rows)
    return len(new_rows)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def import_all(
    engine: Engine | None = None,
    project_root: str | None = None,
    repo_root: str | None = None,
) -> dict[str, int]:
    """Import rows from data/*.jsonl into local DB. Returns upserted counts per table."""
    eng = engine or get_engine()
    data = _data_dir(repo_root)
    return {
        "runs": _import_runs(eng, data / "runs.jsonl", project_root),
        "proposals": _import_proposals(eng, data / "proposals.jsonl", project_root),
        "experience": _import_experience(eng, data / "experience.jsonl", project_root),
        "circuit_breaker": _import_circuit_breaker(eng, data / "circuit_breaker.jsonl"),
        "research_prompts": _import_research_prompts(eng, data / "research_prompts.jsonl"),
    }


def _import_runs(engine: Engine, path: Path, project_root: str | None) -> int:
    rows = _read_jsonl(path, project_root)
    if not rows:
        return 0
    dialect = engine.dialect.name
    count = 0
    with engine.begin() as conn:
        for row in rows:
            p = {
                "run_id": row.get("run_id"),
                "graph_type": row.get("graph_type"),
                "depth": row.get("depth"),
                "mode": row.get("mode"),
                "total_duration_s": row.get("total_duration_s"),
                "per_node_latency_json": row.get("per_node_latency_json"),
                "total_input_tokens": row.get("total_input_tokens"),
                "total_output_tokens": row.get("total_output_tokens"),
                "per_node_tokens_json": row.get("per_node_tokens_json"),
                "retry_count": row.get("retry_count", 0),
                "fallback_triggers": row.get("fallback_triggers", 0),
                "zero_output_events": row.get("zero_output_events", 0),
                "errors_json": row.get("errors_json"),
                "source_count": row.get("source_count"),
                "citation_count": row.get("citation_count"),
                "report_length": row.get("report_length"),
                "test_pass_rate": row.get("test_pass_rate"),
                "loops_completed": row.get("loops_completed"),
                "project_root": row.get("project_root"),
            }
            if dialect == "sqlite":
                conn.execute(
                    text("""INSERT OR REPLACE INTO run_metrics
                        (run_id, graph_type, depth, mode, total_duration_s,
                         per_node_latency_json, total_input_tokens, total_output_tokens,
                         per_node_tokens_json, retry_count, fallback_triggers,
                         zero_output_events, errors_json, source_count, citation_count,
                         report_length, test_pass_rate, loops_completed, project_root)
                        VALUES (:run_id, :graph_type, :depth, :mode, :total_duration_s,
                         :per_node_latency_json, :total_input_tokens, :total_output_tokens,
                         :per_node_tokens_json, :retry_count, :fallback_triggers,
                         :zero_output_events, :errors_json, :source_count, :citation_count,
                         :report_length, :test_pass_rate, :loops_completed, :project_root)"""),
                    p,
                )
            else:
                conn.execute(
                    text("""INSERT INTO run_metrics
                        (run_id, graph_type, depth, mode, total_duration_s,
                         per_node_latency_json, total_input_tokens, total_output_tokens,
                         per_node_tokens_json, retry_count, fallback_triggers,
                         zero_output_events, errors_json, source_count, citation_count,
                         report_length, test_pass_rate, loops_completed, project_root)
                        VALUES (:run_id, :graph_type, :depth, :mode, :total_duration_s,
                         :per_node_latency_json, :total_input_tokens, :total_output_tokens,
                         :per_node_tokens_json, :retry_count, :fallback_triggers,
                         :zero_output_events, :errors_json, :source_count, :citation_count,
                         :report_length, :test_pass_rate, :loops_completed, :project_root)
                        ON CONFLICT (run_id) DO UPDATE SET
                            graph_type=EXCLUDED.graph_type, depth=EXCLUDED.depth,
                            mode=EXCLUDED.mode, total_duration_s=EXCLUDED.total_duration_s,
                            per_node_latency_json=EXCLUDED.per_node_latency_json,
                            total_input_tokens=EXCLUDED.total_input_tokens,
                            total_output_tokens=EXCLUDED.total_output_tokens,
                            per_node_tokens_json=EXCLUDED.per_node_tokens_json,
                            retry_count=EXCLUDED.retry_count,
                            fallback_triggers=EXCLUDED.fallback_triggers,
                            zero_output_events=EXCLUDED.zero_output_events,
                            errors_json=EXCLUDED.errors_json,
                            source_count=EXCLUDED.source_count,
                            citation_count=EXCLUDED.citation_count,
                            report_length=EXCLUDED.report_length,
                            test_pass_rate=EXCLUDED.test_pass_rate,
                            loops_completed=EXCLUDED.loops_completed,
                            project_root=EXCLUDED.project_root"""),
                    p,
                )
            count += 1
    return count


def _import_proposals(engine: Engine, path: Path, project_root: str | None) -> int:
    rows = _read_jsonl(path, project_root)
    if not rows:
        return 0
    dialect = engine.dialect.name
    count = 0
    with engine.begin() as conn:
        for row in rows:
            p = {
                "id": row.get("id"),
                "run_id": row.get("run_id"),
                "graph_type": row.get("graph_type"),
                "parameter": row.get("parameter"),
                "current_value": row.get("current_value"),
                "proposed_value": row.get("proposed_value"),
                "rationale": row.get("rationale"),
                "supporting_metrics_json": row.get("supporting_metrics_json"),
                "severity": row.get("severity"),
                "risk_tier": row.get("risk_tier"),
                "status": row.get("status", "proposed"),
                "applied_at": row.get("applied_at"),
                "outcome_metrics_json": row.get("outcome_metrics_json"),
                "regression_detected": bool(row.get("regression_detected", False)),
            }
            if dialect == "sqlite":
                conn.execute(
                    text("""INSERT OR IGNORE INTO improvement_proposals
                        (id, run_id, graph_type, parameter, current_value, proposed_value,
                         rationale, supporting_metrics_json, severity, risk_tier,
                         status, applied_at, outcome_metrics_json, regression_detected)
                        VALUES (:id, :run_id, :graph_type, :parameter, :current_value,
                         :proposed_value, :rationale, :supporting_metrics_json, :severity,
                         :risk_tier, :status, :applied_at, :outcome_metrics_json,
                         :regression_detected)"""),
                    p,
                )
            else:
                conn.execute(
                    text("""INSERT INTO improvement_proposals
                        (id, run_id, graph_type, parameter, current_value, proposed_value,
                         rationale, supporting_metrics_json, severity, risk_tier,
                         status, applied_at, outcome_metrics_json, regression_detected)
                        VALUES (:id, :run_id, :graph_type, :parameter, :current_value,
                         :proposed_value, :rationale, :supporting_metrics_json, :severity,
                         :risk_tier, :status, :applied_at, :outcome_metrics_json,
                         :regression_detected)
                        ON CONFLICT (id) DO NOTHING"""),
                    p,
                )
            count += 1
    return count


def _import_experience(engine: Engine, path: Path, project_root: str | None) -> int:
    rows = _read_jsonl(path, project_root)
    if not rows:
        return 0
    dialect = engine.dialect.name
    count = 0
    with engine.begin() as conn:
        for row in rows:
            p = {
                "id": row.get("id"),
                "run_id": row.get("run_id"),
                "graph_type": row.get("graph_type"),
                "query_type": row.get("query_type"),
                "query_summary": row.get("query_summary"),
                "depth": row.get("depth"),
                "mode": row.get("mode"),
                "model_chain_json": row.get("model_chain_json"),
                "quality_score": row.get("quality_score"),
                "source_count": row.get("source_count"),
                "total_duration_s": row.get("total_duration_s"),
                "total_tokens": row.get("total_tokens"),
                "success": bool(row.get("success")) if row.get("success") is not None else None,
                "retrieval_strength": row.get("retrieval_strength", 1.0),
                "last_accessed": row.get("last_accessed"),
                "project_version": row.get("project_version"),
                "toolchain_version": row.get("toolchain_version"),
            }
            if dialect == "sqlite":
                conn.execute(
                    text("""INSERT OR REPLACE INTO experience_bank
                        (id, run_id, graph_type, query_type, query_summary, depth, mode,
                         model_chain_json, quality_score, source_count, total_duration_s,
                         total_tokens, success, retrieval_strength, last_accessed,
                         project_version, toolchain_version)
                        VALUES (:id, :run_id, :graph_type, :query_type, :query_summary, :depth,
                         :mode, :model_chain_json, :quality_score, :source_count,
                         :total_duration_s, :total_tokens, :success, :retrieval_strength,
                         :last_accessed, :project_version, :toolchain_version)"""),
                    p,
                )
            else:
                conn.execute(
                    text("""INSERT INTO experience_bank
                        (id, run_id, graph_type, query_type, query_summary, depth, mode,
                         model_chain_json, quality_score, source_count, total_duration_s,
                         total_tokens, success, retrieval_strength, last_accessed,
                         project_version, toolchain_version)
                        VALUES (:id, :run_id, :graph_type, :query_type, :query_summary, :depth,
                         :mode, :model_chain_json, :quality_score, :source_count,
                         :total_duration_s, :total_tokens, :success, :retrieval_strength,
                         :last_accessed, :project_version, :toolchain_version)
                        ON CONFLICT (id) DO NOTHING"""),
                    p,
                )
            count += 1
    return count


def _import_circuit_breaker(engine: Engine, path: Path) -> int:
    # No project_root filter — circuit breaker is global
    rows = _read_jsonl(path)
    if not rows:
        return 0
    dialect = engine.dialect.name
    count = 0
    with engine.begin() as conn:
        for row in rows:
            p = {
                "parameter": row.get("parameter"),
                "frozen_at": row.get("frozen_at"),
                "reason": row.get("reason"),
                "regression_run_id": row.get("regression_run_id"),
            }
            if dialect == "sqlite":
                conn.execute(
                    text("""INSERT OR REPLACE INTO circuit_breaker
                        (parameter, frozen_at, reason, regression_run_id)
                        VALUES (:parameter, :frozen_at, :reason, :regression_run_id)"""),
                    p,
                )
            else:
                conn.execute(
                    text("""INSERT INTO circuit_breaker
                        (parameter, frozen_at, reason, regression_run_id)
                        VALUES (:parameter, :frozen_at, :reason, :regression_run_id)
                        ON CONFLICT (parameter) DO UPDATE SET
                            frozen_at=EXCLUDED.frozen_at, reason=EXCLUDED.reason,
                            regression_run_id=EXCLUDED.regression_run_id"""),
                    p,
                )
            count += 1
    return count


def _import_research_prompts(engine: Engine, path: Path) -> int:
    rows = _read_jsonl(path)
    if not rows:
        return 0
    # Target DB may not have the platform integration-only research_prompts table; skip rather
    # than crashing the whole import_all.
    if not inspect(engine).has_table("research_prompts"):
        return 0
    dialect = engine.dialect.name
    count = 0
    with engine.begin() as conn:
        for row in rows:
            p = {
                "id": row.get("id"),
                "registry_id": row.get("registry_id"),
                "project": row.get("project"),
                "doc_path": row.get("doc_path"),
                "model": row.get("model"),
                "prompt_text": row.get("prompt_text"),
                "run_date": row.get("run_date"),
                "config": json.dumps(row.get("config") or {}),
                "created_at": row.get("created_at"),
                "status": row.get("status", "complete"),
                "query": row.get("query"),
            }
            if dialect == "sqlite":
                conn.execute(
                    text("""INSERT OR IGNORE INTO research_prompts
                        (id, registry_id, project, doc_path, model, prompt_text,
                         run_date, config, created_at, status, query)
                        VALUES (:id, :registry_id, :project, :doc_path, :model, :prompt_text,
                         :run_date, :config, :created_at, :status, :query)"""),
                    p,
                )
            else:
                conn.execute(
                    text("""INSERT INTO research_prompts
                        (id, registry_id, project, doc_path, model, prompt_text,
                         run_date, config, created_at, status, query)
                        VALUES (:id, :registry_id, :project, :doc_path, :model, :prompt_text,
                         :run_date, :config, :created_at, :status, :query)
                        ON CONFLICT (id) DO NOTHING"""),
                    p,
                )
            count += 1
    return count
