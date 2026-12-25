"""RunTrace — event-sourced observability for the TASK-0 loop engine.

The observability backbone of the durable loop engine (design TASK-0, Phase 1 /
T-1.3). Every node run, agent call, verifier check, autonomy decision, escalation,
and merge-gate override is appended as a **typed observation** to an ordered event
log, keyed by a lexically-sortable ``dotted_order`` hierarchy key with ``gen_ai.*``-named
attributes (LangSmith / OpenTelemetry GenAI conventions). A run's ordered observation
subtree is recovered by a ``dotted_order`` prefix query.

**Substrate adoption (TASK-0, 2026-07-19).** RunTrace is declared as the platform integration
substrate ``loop`` system-of-record domain through ``register_domain`` with its
storage-pressure ``RetentionSpec``. The four ``loop_*`` tables remain aido-owned Alembic
tables in that schema; ``ensure_schema`` delegates to the single-owner runner. The
retention engine is supplied by platform integration, while aido supplies the pre-drop distilled-summary
projection and consults the substrate write-refusal guard before a loop starts.

**Independent integrity (T-1.3 failure path).** Trace appends are best-effort: a write
failure never raises into the loop and never corrupts the checkpoint — the loop and its
checkpoint proceed while a health warning is emitted. RunTrace is enrichment, never a hard
dependency of the run.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed observation kinds (the loop's event taxonomy)
# ---------------------------------------------------------------------------

#: The typed observation kinds a loop run emits. Kept as a frozenset (not an enum)
#: so an unknown kind is a soft validation warning, not a hard failure — forward
#: compatibility with observation kinds added by later phases.
OBSERVATION_KINDS = frozenset(
    {
        "node",  # a graph node ran
        "agent_call",  # an executor/agent invocation
        "verifier",  # a verifier/evaluator check (Tier 1/2/3)
        "autonomy_decision",  # an autonomous-vs-gated routing decision
        "escalation",  # a flag-and-escalate / human-gate hand-off
        "merge_gate_override",  # a merge/ship-boundary gate event
        "iteration",
        "transition",
    }
)

RUN_STATUSES = frozenset({"running", "completed", "failed", "halted"})


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, default=str, sort_keys=True)


def _loads(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return value
    return json.loads(value)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def ensure_schema(engine: Engine) -> None:
    """Create the ``loop_*`` RunTrace tables via Alembic (compat shim, TASK-0 T-09).

    The imperative ``CREATE TABLE`` DDL that used to live here is retired — the
    four ``loop_*`` tables are now owned by Alembic (revision 0005), so this
    delegates to the single-owner runner. Safe to call repeatedly. Tests that
    pass a fresh in-memory SQLite engine still get their schema through here.
    """
    from aido.db_engine import init_schema

    init_schema(engine)


# ---------------------------------------------------------------------------
# RunTrace writer / query API
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    """A single typed observation read back from the trace."""

    id: int
    run_id: str
    ts: datetime
    dotted_order: str
    obs_type: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)


class RunTrace:
    """Event-sourced trace writer + query API over the ``loop`` observation store.

    Best-effort by design: :meth:`append` never raises into the caller — a trace
    write failure is logged and swallowed so the loop and its checkpoint proceed
    (T-1.3 independent-integrity invariant).
    """

    def __init__(
        self,
        engine: Engine | None = None,
        *,
        ensure: bool = True,
        terminal_outcome_hook: Callable[[str, Engine], None] | None = None,
    ) -> None:
        if engine is None:
            from aido.db_engine import get_engine

            engine = get_engine()
        self._engine = engine
        self._terminal_outcome_hook = terminal_outcome_hook
        # per-run monotonic sequence for default dotted_order generation
        self._seq: dict[str, int] = {}
        if ensure:
            ensure_schema(engine)

    # -- run lifecycle -----------------------------------------------------

    def start_run(
        self,
        run_id: str,
        contract_name: str,
        *,
        config: dict[str, Any] | None = None,
        budget: dict[str, Any] | None = None,
    ) -> str:
        """Open a run header (status='running'). Returns the run_id."""
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO loop_runs "
                    "(run_id, contract_name, status, started_at, config_json, budget_json) "
                    "VALUES (:run_id, :contract, 'running', :started, :config, :budget)"
                ),
                {
                    "run_id": run_id,
                    "contract": contract_name,
                    "started": _utcnow(),
                    "config": _dumps(config),
                    "budget": _dumps(budget),
                },
            )
        self._seq[run_id] = 0
        return run_id

    def finish_run(
        self,
        run_id: str,
        status: str,
        *,
        summary: dict[str, Any] | None = None,
    ) -> None:
        """Close a run header and (optionally) write its distilled summary."""
        if status not in RUN_STATUSES:
            logger.warning("run_trace: unknown run status %r for %s", status, run_id)
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "UPDATE loop_runs SET status = :status, finished_at = :finished "
                    "WHERE run_id = :run_id"
                ),
                {"status": status, "finished": _utcnow(), "run_id": run_id},
            )
            if summary is not None:
                self._write_summary(conn, run_id, summary)
        if self._terminal_outcome_hook is not None:
            try:
                self._terminal_outcome_hook(run_id, self._engine)
            except Exception:
                logger.exception("run_trace: terminal analyzer hook failed for run %s", run_id)

    def _write_summary(self, conn: Any, run_id: str, summary: dict[str, Any]) -> None:
        # delete-then-insert = portable upsert (idempotent re-distillation, T-1.5)
        conn.execute(
            text("DELETE FROM loop_run_summaries WHERE run_id = :run_id"),
            {"run_id": run_id},
        )
        conn.execute(
            text(
                "INSERT INTO loop_run_summaries "
                "(run_id, outcome, verifier_pass_count, verifier_fail_count, "
                " autonomy_decision_count, gate_count, escalation_count, "
                " total_input_tokens, total_output_tokens, failure_taxonomy_json, distilled_at) "
                "VALUES (:run_id, :outcome, :vp, :vf, :ad, :gc, :ec, :ti, :to, :ft, :da)"
            ),
            {
                "run_id": run_id,
                "outcome": summary.get("outcome"),
                "vp": summary.get("verifier_pass_count", 0),
                "vf": summary.get("verifier_fail_count", 0),
                "ad": summary.get("autonomy_decision_count", 0),
                "gc": summary.get("gate_count", 0),
                "ec": summary.get("escalation_count", 0),
                "ti": summary.get("total_input_tokens"),
                "to": summary.get("total_output_tokens"),
                "ft": _dumps(summary.get("failure_taxonomy")),
                "da": _utcnow(),
            },
        )

    def distill(self, run_id: str) -> dict[str, Any]:
        """Compute + persist the distilled analytics core for a run from its events.

        Idempotent — safe to call at run completion and again at prune time
        (the T-1.5 distilled_projection backstop). Returns the summary dict.
        """
        events = self.get_events(run_id)
        summary: dict[str, Any] = {
            "verifier_pass_count": 0,
            "verifier_fail_count": 0,
            "autonomy_decision_count": 0,
            "gate_count": 0,
            "escalation_count": 0,
        }
        for ev in events:
            if ev.obs_type == "verifier":
                verdict = (ev.attributes or {}).get("verdict")
                if verdict == "pass":
                    summary["verifier_pass_count"] += 1
                elif verdict == "fail":
                    summary["verifier_fail_count"] += 1
            elif ev.obs_type == "autonomy_decision":
                summary["autonomy_decision_count"] += 1
            elif ev.obs_type == "merge_gate_override":
                summary["gate_count"] += 1
            elif ev.obs_type == "escalation":
                summary["escalation_count"] += 1
        with self._engine.begin() as conn:
            self._write_summary(conn, run_id, summary)
        return summary

    # -- event append ------------------------------------------------------

    def append(
        self,
        run_id: str,
        obs_type: str,
        name: str,
        *,
        attributes: dict[str, Any] | None = None,
        dotted_order: str | None = None,
    ) -> str | None:
        """Append a typed observation. Best-effort — never raises into the loop.

        Returns the event's ``dotted_order`` on success, or ``None`` if the write
        was swallowed (independent-integrity invariant, T-1.3).
        """
        if obs_type not in OBSERVATION_KINDS:
            logger.warning("run_trace: unknown observation kind %r", obs_type)
        order = dotted_order or self._next_order(run_id)
        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO loop_events "
                        "(run_id, ts, dotted_order, obs_type, name, attributes_json) "
                        "VALUES (:run_id, :ts, :ord, :type, :name, :attrs)"
                    ),
                    {
                        "run_id": run_id,
                        "ts": _utcnow(),
                        "ord": order,
                        "type": obs_type,
                        "name": name,
                        "attrs": _dumps(attributes),
                    },
                )
            return order
        except Exception:
            logger.warning(
                "run_trace: trace append failed for run %s (%s/%s) — loop proceeds, "
                "trace enrichment skipped",
                run_id,
                obs_type,
                name,
                exc_info=True,
            )
            return None

    def _next_order(self, run_id: str) -> str:
        """Monotonic zero-padded per-run sequence (lexically sortable)."""
        seq = self._seq.get(run_id)
        if seq is None:
            # seed from the DB so ordering survives a fresh RunTrace instance
            with self._engine.connect() as conn:
                row = conn.execute(
                    text("SELECT COUNT(*) FROM loop_events WHERE run_id = :run_id"),
                    {"run_id": run_id},
                ).scalar()
            seq = int(row or 0)
        seq += 1
        self._seq[run_id] = seq
        return f"{seq:010d}"

    # -- query -------------------------------------------------------------

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT * FROM loop_runs WHERE run_id = :run_id"),
                    {"run_id": run_id},
                )
                .mappings()
                .first()
            )
        if row is None:
            return None
        d = dict(row)
        d["config"] = _loads(d.pop("config_json", None))
        d["budget"] = _loads(d.pop("budget_json", None))
        return d

    def get_summary(self, run_id: str) -> dict[str, Any] | None:
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text("SELECT * FROM loop_run_summaries WHERE run_id = :run_id"),
                    {"run_id": run_id},
                )
                .mappings()
                .first()
            )
        if row is None:
            return None
        d = dict(row)
        d["failure_taxonomy"] = _loads(d.pop("failure_taxonomy_json", None))
        return d

    def get_events(self, run_id: str, *, prefix: str | None = None) -> list[Observation]:
        """Return a run's observations ordered by ``dotted_order``.

        With ``prefix`` set, returns only the ordered **subtree** whose
        ``dotted_order`` starts with that prefix (the hierarchy query).
        """
        sql = "SELECT * FROM loop_events WHERE run_id = :run_id"
        params: dict[str, Any] = {"run_id": run_id}
        if prefix is not None:
            sql += " AND dotted_order LIKE :prefix"
            params["prefix"] = prefix + "%"
        sql += " ORDER BY dotted_order ASC, id ASC"
        with self._engine.connect() as conn:
            rows = conn.execute(text(sql), params).mappings().all()
        return [
            Observation(
                id=r["id"],
                run_id=r["run_id"],
                ts=r["ts"],
                dotted_order=r["dotted_order"],
                obs_type=r["obs_type"],
                name=r["name"],
                attributes=_loads(r["attributes_json"]) or {},
            )
            for r in rows
        ]


def new_run_id() -> str:
    """A fresh run id (used by the loop CLI / graph)."""
    return uuid.uuid4().hex
