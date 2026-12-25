"""Reflection database — metrics, proposals, audit trail.

Uses SQLAlchemy Core against a shared engine (Postgres or SQLite).
Schema is managed by Alembic migrations (src/aido/migrations/).
"""

from __future__ import annotations

import json
from statistics import mean, stdev

from sqlalchemy import text
from sqlalchemy.engine import Engine

from aido.reflection import ReflectionChange, RunMetrics

# ---------------------------------------------------------------------------
# Engine singleton
# ---------------------------------------------------------------------------

_engine: Engine | None = None


def get_engine() -> Engine:
    """Return the shared runtime (app-role) engine.

    TASK-0 T-07/T-09: reflection_db no longer owns a private engine or DSN
    logic — it delegates to :mod:`aido.db_engine` so every aido module resolves
    the SAME app-role DSN (``AIDO_DB_DSN`` override → ``AIDO_PLATFORM_DATABASE_URL``
    primary; Postgres-only, no SQLite fallback — T-04) and shares one pool. The
    shared getter also lazily creates the Alembic-owned schema on the interim
    test SQLite engine (no-op on Postgres, where it is admin-provisioned at
    bootstrap).
    """
    from aido import db_engine

    return db_engine.get_engine()


def reset_connection() -> None:
    """Dispose and reset the shared engine singleton (for testing)."""
    from aido import db_engine

    db_engine.reset_engine()


# Keep old name as alias for any callers
get_connection = get_engine


def _ensure_schema(engine: Engine) -> None:
    """Create every aido table on ``engine`` via Alembic (compat shim, TASK-0 T-09).

    The raw per-table ``CREATE TABLE`` DDL that used to live here is retired —
    Alembic is now the single owner of aido's schema (``migrations/versions``).
    Tests still call this to populate a fresh in-memory SQLite engine, so it
    delegates to the Alembic runner.
    """
    from aido.db_engine import init_schema

    init_schema(engine)


# ---------------------------------------------------------------------------
# Run Metrics
# ---------------------------------------------------------------------------


def insert_run_metrics(metrics: RunMetrics, conn: Engine | None = None) -> int:
    """Insert run metrics. Returns the row ID."""
    eng = conn or get_engine()
    dialect = eng.dialect.name
    with eng.begin() as conn:
        if dialect == "sqlite":
            result = conn.execute(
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
                _run_metrics_params(metrics),
            )
        else:
            result = conn.execute(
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
                        project_root=EXCLUDED.project_root
                    RETURNING id"""),
                _run_metrics_params(metrics),
            )
            return result.scalar()
        return result.lastrowid


def _run_metrics_params(metrics: RunMetrics) -> dict:
    return {
        "run_id": metrics.run_id,
        "graph_type": metrics.graph_type,
        "depth": metrics.depth,
        "mode": metrics.mode,
        "total_duration_s": metrics.total_duration_s,
        "per_node_latency_json": json.dumps(metrics.per_node_latency),
        "total_input_tokens": metrics.total_input_tokens,
        "total_output_tokens": metrics.total_output_tokens,
        "per_node_tokens_json": json.dumps(metrics.per_node_tokens),
        "retry_count": metrics.retry_count,
        "fallback_triggers": metrics.fallback_triggers,
        "zero_output_events": metrics.zero_output_events,
        "errors_json": json.dumps(metrics.errors),
        "source_count": metrics.source_count,
        "citation_count": metrics.citation_count,
        "report_length": metrics.report_length,
        "test_pass_rate": metrics.test_pass_rate,
        "loops_completed": metrics.loops_completed,
        "project_root": metrics.project_root,
    }


def get_recent_runs(
    graph_type: str,
    limit: int = 10,
    project_root: str | None = None,
    conn: Engine | None = None,
) -> list[dict]:
    """Get the N most recent runs for a graph type, optionally filtered by project."""
    eng = conn or get_engine()
    with eng.connect() as conn:
        if project_root is not None:
            rows = (
                conn.execute(
                    text(
                        "SELECT * FROM run_metrics WHERE graph_type = :gt AND project_root = :pr "
                        "ORDER BY created_at DESC LIMIT :lim"
                    ),
                    {"gt": graph_type, "pr": project_root, "lim": limit},
                )
                .mappings()
                .all()
            )
        else:
            rows = (
                conn.execute(
                    text(
                        "SELECT * FROM run_metrics WHERE graph_type = :gt "
                        "ORDER BY created_at DESC LIMIT :lim"
                    ),
                    {"gt": graph_type, "lim": limit},
                )
                .mappings()
                .all()
            )
    return [dict(r) for r in rows]


def get_baseline_stats(
    graph_type: str,
    limit: int = 10,
    project_root: str | None = None,
    conn: Engine | None = None,
) -> dict:
    """Compute rolling mean and stddev for key metrics over the last N runs."""
    runs = get_recent_runs(graph_type, limit=limit, project_root=project_root, conn=conn)
    if not runs:
        return {}

    metrics_keys = [
        "total_duration_s",
        "retry_count",
        "fallback_triggers",
        "total_input_tokens",
        "total_output_tokens",
    ]

    stats: dict = {}
    for key in metrics_keys:
        values = [r[key] for r in runs if r.get(key) is not None]
        if len(values) >= 2:
            stats[key] = {"mean": mean(values), "std": stdev(values), "n": len(values)}
        elif len(values) == 1:
            stats[key] = {"mean": values[0], "std": 0.0, "n": 1}

    return stats


# ---------------------------------------------------------------------------
# Audit Log
# ---------------------------------------------------------------------------


def log_audit_entry(
    run_id: str,
    graph_type: str,
    change: ReflectionChange,
    approval_mode: str = "auto",
    conn: Engine | None = None,
) -> int:
    """Log a reflection action to the audit trail. Returns row ID."""
    eng = conn or get_engine()
    action = "apply" if change.applied else "propose"
    if change.level in ("L1", "L2"):
        action = f"micro_{action}"
    approval_status = "auto_approved" if change.applied else "pending"

    with eng.begin() as conn:
        if eng.dialect.name == "sqlite":
            result = conn.execute(
                text("""INSERT INTO reflection_audit_log
                    (run_id, graph_type, action, level, node_name, parameter,
                     old_value, new_value, rationale, approval_mode, approval_status,
                     approved_by)
                    VALUES (:run_id, :graph_type, :action, :level, :node_name, :parameter,
                     :old_value, :new_value, :rationale, :approval_mode, :approval_status,
                     :approved_by)"""),
                {
                    "run_id": run_id,
                    "graph_type": graph_type,
                    "action": action,
                    "level": change.level,
                    "node_name": change.node_name,
                    "parameter": change.parameter,
                    "old_value": change.current_value,
                    "new_value": change.proposed_value,
                    "rationale": change.reason,
                    "approval_mode": approval_mode,
                    "approval_status": approval_status,
                    "approved_by": "system" if change.applied else None,
                },
            )
            return result.lastrowid
        else:
            result = conn.execute(
                text("""INSERT INTO reflection_audit_log
                    (run_id, graph_type, action, level, node_name, parameter,
                     old_value, new_value, rationale, approval_mode, approval_status,
                     approved_by)
                    VALUES (:run_id, :graph_type, :action, :level, :node_name, :parameter,
                     :old_value, :new_value, :rationale, :approval_mode, :approval_status,
                     :approved_by)
                    RETURNING id"""),
                {
                    "run_id": run_id,
                    "graph_type": graph_type,
                    "action": action,
                    "level": change.level,
                    "node_name": change.node_name,
                    "parameter": change.parameter,
                    "old_value": change.current_value,
                    "new_value": change.proposed_value,
                    "rationale": change.reason,
                    "approval_mode": approval_mode,
                    "approval_status": approval_status,
                    "approved_by": "system" if change.applied else None,
                },
            )
            return result.scalar()


def get_audit_log(
    run_id: str | None = None,
    level: str | None = None,
    limit: int = 50,
    conn: Engine | None = None,
) -> list[dict]:
    """Query the audit log with optional filters."""
    eng = conn or get_engine()
    query = "SELECT * FROM reflection_audit_log WHERE 1=1"
    params: dict = {}

    if run_id:
        query += " AND run_id = :run_id"
        params["run_id"] = run_id
    if level:
        query += " AND level = :level"
        params["level"] = level

    query += " ORDER BY created_at DESC LIMIT :limit"
    params["limit"] = limit

    with eng.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Proposals
# ---------------------------------------------------------------------------


def insert_proposal(
    run_id: str,
    graph_type: str,
    parameter: str,
    current_value: str,
    proposed_value: str,
    rationale: str,
    risk_tier: str,
    severity: str = "",
    supporting_metrics: dict | None = None,
    conn: Engine | None = None,
) -> int:
    """Insert an improvement proposal. Returns the row ID."""
    eng = conn or get_engine()
    params = {
        "run_id": run_id,
        "graph_type": graph_type,
        "parameter": parameter,
        "current_value": current_value,
        "proposed_value": proposed_value,
        "rationale": rationale,
        "supporting_metrics_json": json.dumps(supporting_metrics) if supporting_metrics else None,
        "severity": severity,
        "risk_tier": risk_tier,
    }
    with eng.begin() as conn:
        if eng.dialect.name == "sqlite":
            result = conn.execute(
                text("""INSERT INTO improvement_proposals
                    (run_id, graph_type, parameter, current_value, proposed_value,
                     rationale, supporting_metrics_json, severity, risk_tier)
                    VALUES (:run_id, :graph_type, :parameter, :current_value, :proposed_value,
                     :rationale, :supporting_metrics_json, :severity, :risk_tier)"""),
                params,
            )
            return result.lastrowid
        else:
            result = conn.execute(
                text("""INSERT INTO improvement_proposals
                    (run_id, graph_type, parameter, current_value, proposed_value,
                     rationale, supporting_metrics_json, severity, risk_tier)
                    VALUES (:run_id, :graph_type, :parameter, :current_value, :proposed_value,
                     :rationale, :supporting_metrics_json, :severity, :risk_tier)
                    RETURNING id"""),
                params,
            )
            return result.scalar()


def get_pending_proposals(conn: Engine | None = None) -> list[dict]:
    """Get all proposals awaiting approval."""
    eng = conn or get_engine()
    with eng.connect() as conn:
        rows = (
            conn.execute(
                text(
                    "SELECT * FROM improvement_proposals "
                    "WHERE status = 'proposed' ORDER BY created_at DESC"
                )
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def approve_proposal(proposal_id: int, conn: Engine | None = None) -> bool:
    """Approve a pending proposal. Returns True if found and updated."""
    eng = conn or get_engine()
    with eng.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE improvement_proposals SET status = 'applied', "
                "applied_at = CURRENT_TIMESTAMP "
                "WHERE id = :id AND status = 'proposed'"
            ),
            {"id": proposal_id},
        )
    return result.rowcount > 0


def reject_proposal(
    proposal_id: int,
    reason: str = "",
    conn: Engine | None = None,
) -> bool:
    """Reject a pending proposal. Returns True if found and updated."""
    eng = conn or get_engine()
    with eng.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE improvement_proposals SET status = 'rejected' "
                "WHERE id = :id AND status = 'proposed'"
            ),
            {"id": proposal_id},
        )
    return result.rowcount > 0


# ---------------------------------------------------------------------------
# Prompt Feedback
# ---------------------------------------------------------------------------


def insert_prompt_feedback(
    run_id: str | None,
    comment: str,
    line_start: int | None = None,
    line_end: int | None = None,
    edited_text: str | None = None,
    conn: Engine | None = None,
) -> int:
    """Insert a prompt feedback item. Returns the row ID."""
    eng = conn or get_engine()
    params = {
        "run_id": run_id,
        "line_start": line_start,
        "line_end": line_end,
        "comment": comment,
        "edited_text": edited_text,
    }
    with eng.begin() as conn:
        if eng.dialect.name == "sqlite":
            result = conn.execute(
                text("""INSERT INTO prompt_feedback
                    (run_id, line_start, line_end, comment, edited_text)
                    VALUES (:run_id, :line_start, :line_end, :comment, :edited_text)"""),
                params,
            )
            return result.lastrowid
        else:
            result = conn.execute(
                text("""INSERT INTO prompt_feedback
                    (run_id, line_start, line_end, comment, edited_text)
                    VALUES (:run_id, :line_start, :line_end, :comment, :edited_text)
                    RETURNING id"""),
                params,
            )
            return result.scalar()


def get_pending_prompt_feedback(conn: Engine | None = None) -> list[dict]:
    """Get all prompt feedback items with status 'pending'."""
    eng = conn or get_engine()
    with eng.connect() as conn:
        rows = (
            conn.execute(
                text(
                    "SELECT * FROM prompt_feedback WHERE status = 'pending' "
                    "ORDER BY created_at DESC, id DESC"
                )
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows]


def address_prompt_feedback(feedback_id: int, conn: Engine | None = None) -> bool:
    """Mark a feedback item as addressed. Returns True if found and updated."""
    eng = conn or get_engine()
    with eng.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE prompt_feedback SET status = 'addressed', "
                "addressed_at = CURRENT_TIMESTAMP "
                "WHERE id = :id AND status = 'pending'"
            ),
            {"id": feedback_id},
        )
    return result.rowcount > 0


def dismiss_prompt_feedback(feedback_id: int, conn: Engine | None = None) -> bool:
    """Mark a feedback item as dismissed. Returns True if found and updated."""
    eng = conn or get_engine()
    with eng.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE prompt_feedback SET status = 'dismissed' "
                "WHERE id = :id AND status = 'pending'"
            ),
            {"id": feedback_id},
        )
    return result.rowcount > 0


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------


def is_parameter_frozen(parameter: str, conn: Engine | None = None) -> bool:
    """Check if a parameter is frozen by the circuit breaker."""
    eng = conn or get_engine()
    with eng.connect() as conn:
        row = conn.execute(
            text("SELECT 1 FROM circuit_breaker WHERE parameter = :p"),
            {"p": parameter},
        ).fetchone()
    return row is not None


def freeze_parameter(
    parameter: str,
    reason: str,
    run_id: str,
    conn: Engine | None = None,
) -> None:
    """Freeze a parameter via the circuit breaker."""
    eng = conn or get_engine()
    with eng.begin() as conn:
        if eng.dialect.name == "sqlite":
            conn.execute(
                text(
                    "INSERT OR REPLACE INTO circuit_breaker "
                    "(parameter, frozen_at, reason, regression_run_id) "
                    "VALUES (:p, CURRENT_TIMESTAMP, :r, :run_id)"
                ),
                {"p": parameter, "r": reason, "run_id": run_id},
            )
        else:
            conn.execute(
                text(
                    "INSERT INTO circuit_breaker "
                    "(parameter, frozen_at, reason, regression_run_id) "
                    "VALUES (:p, CURRENT_TIMESTAMP, :r, :run_id) "
                    "ON CONFLICT (parameter) DO UPDATE SET "
                    "frozen_at=CURRENT_TIMESTAMP, reason=EXCLUDED.reason, "
                    "regression_run_id=EXCLUDED.regression_run_id"
                ),
                {"p": parameter, "r": reason, "run_id": run_id},
            )


# ---------------------------------------------------------------------------
# Experience Bank
# ---------------------------------------------------------------------------


def insert_experience(
    run_id: str,
    graph_type: str,
    query_summary: str,
    depth: str,
    mode: str,
    model_chain: list[str],
    quality_score: float,
    source_count: int | None,
    total_duration_s: float,
    total_tokens: int,
    success: bool,
    project_root: str | None = None,
    conn: Engine | None = None,
) -> int:
    """Insert a run outcome into the experience bank. Returns the row ID."""
    eng = conn or get_engine()
    params = {
        "run_id": run_id,
        "graph_type": graph_type,
        "query_summary": query_summary,
        "depth": depth,
        "mode": mode,
        "model_chain_json": json.dumps(model_chain),
        "quality_score": quality_score,
        "source_count": source_count,
        "total_duration_s": total_duration_s,
        "total_tokens": total_tokens,
        "success": success,
        "project_root": project_root,
    }
    with eng.begin() as conn:
        if eng.dialect.name == "sqlite":
            result = conn.execute(
                text("""INSERT INTO experience_bank
                    (run_id, graph_type, query_summary, depth, mode, model_chain_json,
                     quality_score, source_count, total_duration_s, total_tokens,
                     success, project_root, last_accessed)
                    VALUES (:run_id, :graph_type, :query_summary, :depth, :mode,
                     :model_chain_json, :quality_score, :source_count, :total_duration_s,
                     :total_tokens, :success, :project_root, CURRENT_TIMESTAMP)"""),
                params,
            )
            return result.lastrowid
        else:
            result = conn.execute(
                text("""INSERT INTO experience_bank
                    (run_id, graph_type, query_summary, depth, mode, model_chain_json,
                     quality_score, source_count, total_duration_s, total_tokens,
                     success, project_root, last_accessed)
                    VALUES (:run_id, :graph_type, :query_summary, :depth, :mode,
                     :model_chain_json, :quality_score, :source_count, :total_duration_s,
                     :total_tokens, :success, :project_root, CURRENT_TIMESTAMP)
                    RETURNING id"""),
                params,
            )
            return result.scalar()


def get_similar_experiences(
    graph_type: str,
    depth: str | None = None,
    limit: int = 10,
    project_root: str | None = None,
    conn: Engine | None = None,
) -> list[dict]:
    """Retrieve similar past experiences for comparison.

    Bumps retrieval_strength and last_accessed on each returned entry.
    """
    eng = conn or get_engine()
    query = "SELECT * FROM experience_bank WHERE graph_type = :gt AND retrieval_strength > 0"
    params: dict = {"gt": graph_type}
    if depth is not None:
        query += " AND depth = :depth"
        params["depth"] = depth
    if project_root is not None:
        query += " AND project_root = :pr"
        params["pr"] = project_root
    query += " ORDER BY created_at DESC LIMIT :lim"
    params["lim"] = limit

    with eng.connect() as conn:
        rows = conn.execute(text(query), params).mappings().all()
    results = [dict(r) for r in rows]

    if results:
        with eng.begin() as conn:
            for r in results:
                new_strength = min(1.0, (r.get("retrieval_strength") or 0.5) + 0.1)
                conn.execute(
                    text(
                        "UPDATE experience_bank SET retrieval_strength = :s, "
                        "last_accessed = CURRENT_TIMESTAMP WHERE id = :id"
                    ),
                    {"s": new_strength, "id": r["id"]},
                )

    return results


def search_experiences(
    query: str,
    graph_type: str | None = None,
    limit: int = 5,
    project_root: str | None = None,
    conn: Engine | None = None,
) -> list[dict]:
    """Full-text search over experience bank entries.

    SQLite: FTS5 MATCH query.
    Postgres: tsvector @@ to_tsquery.
    """
    eng = conn or get_engine()
    dialect = eng.dialect.name

    with eng.connect() as conn:
        if dialect == "sqlite":
            base = (
                "SELECT e.* FROM experience_bank e "
                "JOIN experience_fts f ON e.id = f.rowid "
                "WHERE experience_fts MATCH :q AND e.retrieval_strength > 0"
            )
            params: dict = {"q": query}
            if graph_type:
                base += " AND e.graph_type = :gt"
                params["gt"] = graph_type
            if project_root is not None:
                base += " AND e.project_root = :pr"
                params["pr"] = project_root
            base += " ORDER BY rank LIMIT :lim"
            params["lim"] = limit
            rows = conn.execute(text(base), params).mappings().all()
        else:
            base = (
                "SELECT e.* FROM experience_bank e "
                "WHERE e.query_summary_tsv @@ to_tsquery('english', :q) "
                "AND e.retrieval_strength > 0"
            )
            params = {"q": query}
            if graph_type:
                base += " AND e.graph_type = :gt"
                params["gt"] = graph_type
            if project_root is not None:
                base += " AND e.project_root = :pr"
                params["pr"] = project_root
            base += " LIMIT :lim"
            params["lim"] = limit
            rows = conn.execute(text(base), params).mappings().all()

    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Outcome Tracking
# ---------------------------------------------------------------------------


def record_outcome(
    proposal_id: int,
    outcome: str,
    evidence: str = "",
    conn: Engine | None = None,
) -> None:
    """Record the outcome of a previously applied proposal.

    If outcome is 'regressed', freezes the parameter via circuit breaker.
    """
    eng = conn or get_engine()
    outcome_data = json.dumps({"outcome": outcome, "evidence": evidence})

    regression_param = None
    regression_run = None
    with eng.begin() as c:
        c.execute(
            text(
                "UPDATE improvement_proposals SET outcome_metrics_json = :od, "
                "regression_detected = :rd WHERE id = :id"
            ),
            {"od": outcome_data, "rd": outcome == "regressed", "id": proposal_id},
        )
        if outcome == "regressed":
            row = (
                c.execute(
                    text("SELECT parameter, run_id FROM improvement_proposals WHERE id = :id"),
                    {"id": proposal_id},
                )
                .mappings()
                .fetchone()
            )
            if row:
                regression_param = row["parameter"]
                regression_run = row["run_id"]

    if regression_param:
        freeze_parameter(
            regression_param,
            f"Regression detected after applying proposal {proposal_id}",
            regression_run,
            conn=eng,
        )


def outcome_check(
    graph_type: str,
    observation_window: int = 3,
    conn: Engine | None = None,
) -> list[dict]:
    """Check applied proposals that have been observed for enough runs."""
    eng = conn or get_engine()
    with eng.connect() as conn:
        rows = (
            conn.execute(
                text("""SELECT p.id as proposal_id, p.parameter, p.run_id as proposal_run_id,
                      p.current_value, p.proposed_value, p.applied_at,
                      (SELECT COUNT(*) FROM run_metrics rm
                       WHERE rm.graph_type = :gt AND rm.created_at > p.applied_at) as runs_since
               FROM improvement_proposals p
               WHERE p.graph_type = :gt AND p.status = 'applied'
                     AND p.outcome_metrics_json IS NULL"""),
                {"gt": graph_type},
            )
            .mappings()
            .all()
        )
    return [dict(r) for r in rows if r["runs_since"] >= observation_window]


# ---------------------------------------------------------------------------
# Episodic to Semantic Promotion
# ---------------------------------------------------------------------------


def check_promotions(
    graph_type: str,
    min_applications: int = 3,
    min_success_rate: float = 0.8,
    conn: Engine | None = None,
) -> list[dict]:
    """Check if any recurring patterns should be promoted to permanent rules."""
    eng = conn or get_engine()
    dialect = eng.dialect.name

    if dialect == "sqlite":
        json_extract = "json_extract(outcome_metrics_json, '$.outcome')"
    else:
        json_extract = "outcome_metrics_json::json->>'outcome'"

    with eng.connect() as conn:
        rows = (
            conn.execute(
                text(f"""SELECT parameter,
                      COUNT(*) as total,
                      SUM(CASE WHEN {json_extract} = 'improved' THEN 1 ELSE 0 END) as improved,
                      SUM(CASE WHEN {json_extract} = 'regressed' THEN 1 ELSE 0 END) as regressed
               FROM improvement_proposals
               WHERE graph_type = :gt AND status = 'applied' AND outcome_metrics_json IS NOT NULL
               GROUP BY parameter
               HAVING COUNT(*) >= :min_app"""),
                {"gt": graph_type, "min_app": min_applications},
            )
            .mappings()
            .all()
        )

    promotions = []
    for r in rows:
        row = dict(r)
        if row["total"] == 0:
            continue
        success_rate = row["improved"] / row["total"]
        if success_rate < min_success_rate:
            continue

        with eng.connect() as conn:
            recent = (
                conn.execute(
                    text(f"""SELECT {json_extract} as outcome
                   FROM improvement_proposals
                   WHERE graph_type = :gt AND parameter = :p AND status = 'applied'
                         AND outcome_metrics_json IS NOT NULL
                   ORDER BY applied_at DESC LIMIT 3"""),
                    {"gt": graph_type, "p": row["parameter"]},
                )
                .mappings()
                .all()
            )
        if any(r2["outcome"] == "regressed" for r2 in recent):
            continue

        promotions.append(
            {
                "parameter": row["parameter"],
                "total_applications": row["total"],
                "improved": row["improved"],
                "success_rate": success_rate,
            }
        )

    return promotions


# ---------------------------------------------------------------------------
# Ebbinghaus Decay
# ---------------------------------------------------------------------------


def decay_experiences(
    max_age_days: int = 30,
    decay_threshold: float = 0.3,
    conn: Engine | None = None,
) -> int:
    """Apply Ebbinghaus-style decay to experience bank entries.

    Entries with retrieval_strength below decay_threshold and older than
    max_age_days are soft-deleted (strength set to 0).
    Returns number of entries decayed.
    """
    eng = conn or get_engine()
    dialect = eng.dialect.name

    with eng.begin() as conn:
        if dialect == "sqlite":
            result = conn.execute(
                text("""UPDATE experience_bank
                   SET retrieval_strength = 0.0
                   WHERE retrieval_strength > 0
                         AND retrieval_strength < :thresh
                         AND last_accessed < datetime('now', :age)"""),
                {"thresh": decay_threshold, "age": f"-{max_age_days} days"},
            )
        else:
            result = conn.execute(
                text("""UPDATE experience_bank
                   SET retrieval_strength = 0.0
                   WHERE retrieval_strength > 0
                         AND retrieval_strength < :thresh
                         AND last_accessed < NOW() - INTERVAL :age"""),
                {"thresh": decay_threshold, "age": f"{max_age_days} days"},
            )
    return result.rowcount
