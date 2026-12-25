"""Off-path per-run analyzer trigger (TASK-0 Phase 6).

Loop completion persists first, then :func:`enqueue_analyzer_pass` starts a daemon
worker.  The worker normalizes the completed trace, invokes the storage-agnostic
sweep, and folds every occurrence into Phase 5's recommendation recurrence
aggregate.  Its failures are deliberately isolated from the completed loop run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from threading import Thread
from typing import Any, Protocol
from uuid import uuid4

from sqlalchemy.engine import Engine

from aido.analyzer.recommendations import FindingOccurrence, Recommendation, cluster_finding
from aido.analyzer.sweep import run_sweep
from aido.optional_deps import MissingPlatformError, require_platform

logger = logging.getLogger(__name__)


class ThreadFactory(Protocol):
    """The tiny thread seam makes off-path failure isolation unit-testable."""

    def __call__(self, *, target: Callable[[], None], daemon: bool, name: str) -> Thread: ...


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _recommendation_row(recommendation: Recommendation) -> dict[str, object]:
    """Map the Phase-5 pure data shape to its declared relational row."""
    return asdict(recommendation)


def _finding_row(finding: FindingOccurrence) -> dict[str, object]:
    """Map immutable Phase-5 occurrence evidence to its relational row."""
    return {
        "finding_id": finding.finding_id,
        "sweep_id": finding.sweep_id,
        "run_id": finding.run_id,
        "doc_id": finding.doc_id,
        "tier": finding.tier,
        "raw_severity": finding.raw_severity,
        "raw_confidence": finding.raw_confidence,
        "fingerprint": finding.fingerprint,
        "evidence": dict(finding.evidence),
        "recommendation_id": finding.recommendation_id,
        "created_at": finding.created_at,
    }


def persist_findings(
    transaction: Any,
    findings: Sequence[Any],
    *,
    sweep_id: str,
    run_id: str | None,
    now: datetime | None = None,
) -> int:
    """Persist raw findings and their Phase-5 recommendation clusters atomically.

    ``transaction`` is a relational ``RelationalTransaction`` in live wiring.  It is
    intentionally passed in so the nightly batch can include its watermark update
    in the same transaction.
    """
    timestamp = now or _utcnow()
    recommendations = list(transaction.select_rows("analyzer_recommendations", limit=1_000))
    written = 0
    for finding in findings:
        occurrence = FindingOccurrence(
            finding_id=str(uuid4()),
            sweep_id=sweep_id,
            run_id=run_id,
            doc_id=None,
            tier=finding.tier,
            raw_severity=finding.severity,
            raw_confidence=finding.confidence,
            fingerprint=finding.fingerprint,
            evidence=dict(finding.evidence),
            recommendation_id=None,
            created_at=timestamp,
        )
        clustered = cluster_finding(
            occurrence,
            recommendations,
            title=finding.title,
            rubric=finding.metric,
            now=timestamp,
        )
        if clustered.created:
            transaction.insert_rows(
                "analyzer_recommendations", [_recommendation_row(clustered.recommendation)]
            )
            recommendations.append(_recommendation_row(clustered.recommendation))
        else:
            transaction.update_rows(
                "analyzer_recommendations",
                values={
                    key: value
                    for key, value in _recommendation_row(clustered.recommendation).items()
                    if key
                    in {
                        "severity",
                        "confidence",
                        "priority_score",
                        "occurrence_count",
                        "corroborated",
                        "last_seen",
                        "updated_at",
                    }
                },
                where=_eq("rec_id", clustered.recommendation.rec_id),
            )
            recommendations = [
                _recommendation_row(clustered.recommendation)
                if row["rec_id"] == clustered.recommendation.rec_id
                else row
                for row in recommendations
            ]
        transaction.insert_rows("analyzer_findings", [_finding_row(clustered.finding)])
        written += 1
    return written


def _eq(column: str, value: object) -> object:
    """Import the relational typed predicate only for live persistence paths."""
    Eq = require_platform("substrate.predicates", feature="per-run analyzer").Eq

    return Eq(column, value)


def run_analyzer_pass(
    run_id: str,
    engine: Engine,
    *,
    analyzer_handle: Any | None = None,
    analyst: Any | None = None,
) -> int:
    """Ingest and sweep one terminal run, then persist its recommendation evidence."""
    relational = require_platform("substrate.relational", feature="per-run analyzer").relational

    from aido.analyzer.domain import register_analyzer_domain
    from aido.analyzer.ingest import ingest_run

    handle = analyzer_handle or register_analyzer_domain()
    ingest_run(engine, run_id, schema=handle.schema)
    with relational(handle) as transaction:
        events = list(
            transaction.select_rows("analyzer_events", where=_eq("run_id", run_id), limit=1_000)
        )
        findings = run_sweep(events, analyst=analyst)
        return persist_findings(
            transaction,
            findings,
            sweep_id=f"per-run:{run_id}:{uuid4().hex}",
            run_id=run_id,
        )


def enqueue_analyzer_pass(
    run_id: str,
    engine: Engine,
    *,
    analyzer_pass: Callable[[str, Engine], object] = run_analyzer_pass,
    thread_factory: ThreadFactory = Thread,
) -> None:
    """Start analysis after a terminal outcome without delaying its completion path.

    Both worker failures and a rare failure to start the worker are logged and
    swallowed.  The caller has already persisted the terminal outcome and must
    never see an analyzer exception.
    """

    def _run() -> None:
        try:
            analyzer_pass(run_id, engine)
        except MissingPlatformError as exc:
            logger.warning("analyzer per-run pass skipped: %s", exc)
        except Exception:
            logger.exception("analyzer per-run pass failed for completed run %s", run_id)

    try:
        thread_factory(target=_run, daemon=True, name=f"aido-analyzer-{run_id[:12]}").start()
    except Exception:
        logger.exception("analyzer per-run pass could not be enqueued for run %s", run_id)
