"""Nightly windowed cross-run analyzer batch (TASK-0 Phase 6).

The per-run trigger gives prompt feedback, while this job analyzes shapes that one
run cannot reveal: changing verifier-failure rates and recurring failures across
a window of terminal runs.  It also ingests completed traces absent from the event
log, covering a missed trigger.  The watermark advances only in the transaction
that persists all findings and recommendations.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from uuid import uuid4
from weakref import WeakKeyDictionary

from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from aido.analyzer.deterministic import MUST_FIX, WORTH_CONSIDERING, Finding
from aido.analyzer.generative import Analyst
from aido.analyzer.sweep import run_sweep
from aido.analyzer.trigger import persist_findings
from aido.backends.turn import BackgroundReapError
from aido.optional_deps import MissingPlatformError, require_platform

logger = logging.getLogger(__name__)

_JOB_NAME = "nightly_cross_run"
_LOCK_JOB_NAME = f"{_JOB_NAME}:in_progress"
_JUDGE_ATTEMPT_JOB_NAME = f"{_JOB_NAME}:judge_attempt"
_TERMINAL_STATUSES = ("completed", "failed", "halted")
_GUARD_MUTEX = threading.Lock()
_FALLBACK_LOCKS: WeakKeyDictionary[Any, threading.Lock] = WeakKeyDictionary()
_FALLBACK_JUDGE_ATTEMPTS: WeakKeyDictionary[Any, set[str]] = WeakKeyDictionary()


class CrossRunBatchError(RuntimeError):  # pragma: no mutate block
    """A nightly read or atomic persistence operation did not complete."""


class CrossRunBatchInProgressError(CrossRunBatchError):
    """Another nightly cross-run batch invocation already holds the single-flight lock."""


@dataclass(frozen=True)
class CrossRunConfig:  # pragma: no mutate block
    """Window and minimum data needed for cross-run-only signals."""

    window: timedelta = timedelta(days=7)
    baseline_runs: int = 2
    recent_runs: int = 1
    regression_delta: float = 0.25
    recurring_failure_min: int = 3
    judge_call_cap: int = 1
    batch_lock_ttl: timedelta = timedelta(hours=2)

    def __post_init__(self) -> None:
        if self.window <= timedelta():
            raise ValueError("window must be positive")
        if self.baseline_runs < 2 or self.recent_runs < 1:
            raise ValueError(
                "cross-run regression needs at least two baseline runs and one recent run"
            )
        if not 0.0 < self.regression_delta <= 1.0:
            raise ValueError("regression_delta must be greater than 0 and at most 1")
        if self.recurring_failure_min < 2:
            raise ValueError("recurring_failure_min must be at least 2")
        if self.judge_call_cap < 1:
            raise ValueError("judge_call_cap must be at least 1")
        if self.batch_lock_ttl <= timedelta():
            raise ValueError("batch_lock_ttl must be positive")


@dataclass(frozen=True)
class Watermark:  # pragma: no mutate block
    """Lexicographic terminal-run position used to resume a nightly job."""

    finished_at: datetime | None = None
    run_id: str | None = None


@dataclass(frozen=True)
class NightlyBatchResult:  # pragma: no mutate block
    """Observable result of one completed nightly batch."""

    missed_run_ids: tuple[str, ...]
    finding_count: int
    watermark: Watermark


class CrossRunRepository(Protocol):  # pragma: no mutate block
    """Persistence boundary; live code uses declared relations, tests use an in-memory fake."""

    def load_watermark(self) -> Watermark: ...

    def terminal_runs(self) -> Sequence[dict[str, Any]]: ...

    def has_events(self, run_id: str) -> bool: ...

    def ingest(self, run_id: str) -> None: ...

    def load_events(self) -> Sequence[dict[str, Any]]: ...

    def persist_and_advance(
        self, findings: Sequence[Finding], watermark: Watermark, *, sweep_id: str
    ) -> None: ...


def _utcnow() -> datetime:  # pragma: no mutate block
    return datetime.now(UTC)


def _as_datetime(value: Any) -> datetime | None:  # pragma: no mutate block
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    raise ValueError(f"unsupported timestamp value: {value!r}")


def _run_key(run: dict[str, Any]) -> tuple[datetime, str]:  # pragma: no mutate block
    finished_at = _as_datetime(run.get("finished_at"))
    run_id = run.get("run_id")
    if finished_at is None or not isinstance(run_id, str):
        raise ValueError("terminal run is missing finished_at or run_id")
    return finished_at, run_id


def runs_after_watermark(
    runs: Iterable[dict[str, Any]], watermark: Watermark
) -> list[dict[str, Any]]:  # pragma: no mutate block
    """Return terminal runs after a stable timestamp-plus-id watermark."""
    floor = (watermark.finished_at, watermark.run_id)
    ready = [run for run in runs if run.get("status") in _TERMINAL_STATUSES]
    ordered = sorted(ready, key=_run_key)
    if watermark.finished_at is None or watermark.run_id is None:
        return ordered
    return [run for run in ordered if _run_key(run) > floor]


def window_events(
    events: Iterable[dict[str, Any]], config: CrossRunConfig, *, now: datetime | None = None
) -> list[dict[str, Any]]:  # pragma: no mutate block
    """Keep only timestamped observations in the batch's configured time window."""
    cutoff = (now or _utcnow()) - config.window
    return [event for event in events if (_as_datetime(event.get("ts")) or cutoff) >= cutoff]


def _failure_rate(events: Iterable[dict[str, Any]]) -> float:  # pragma: no mutate block
    verifier_events = [event for event in events if event.get("type") == "verifier"]
    if not verifier_events:
        return 0.0
    failures = sum(
        (event.get("attributes") or {}).get("gen_ai.verifier.outcome") == "fail"
        for event in verifier_events
    )
    return failures / len(verifier_events)


def cross_run_findings(
    events: Sequence[dict[str, Any]], config: CrossRunConfig
) -> list[Finding]:  # pragma: no mutate block
    """Emit recurrence and regression findings requiring multiple distinct runs."""
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if isinstance(event.get("run_id"), str):
            by_run[event["run_id"]].append(event)

    findings: list[Finding] = []
    failures: dict[tuple[str, str], set[str]] = defaultdict(set)
    for run_id, run_events in by_run.items():
        for event in run_events:
            attributes = event.get("attributes") or {}
            if (
                event.get("type") == "verifier"
                and attributes.get("gen_ai.verifier.outcome") == "fail"
            ):
                failures[
                    (
                        str(attributes.get("gen_ai.node.name") or "verifier"),
                        str(attributes.get("gen_ai.verifier.tier") or ""),
                    )
                ].add(run_id)
    for (node, tier), run_ids in sorted(failures.items()):
        if len(run_ids) >= config.recurring_failure_min:
            findings.append(
                Finding(
                    metric="cross_run_recurring_failure",
                    severity=MUST_FIX,
                    title=f"Recurring verifier failure at {node} across {len(run_ids)} runs",
                    fingerprint=f"cross_run_recurring_failure:{node}:{tier}",
                    evidence={"node": node, "tier": tier, "run_ids": sorted(run_ids)},
                )
            )

    ordered_runs = sorted(
        by_run,
        key=lambda run_id: max(
            _as_datetime(event.get("ts")) or datetime.min.replace(tzinfo=UTC)
            for event in by_run[run_id]
        ),
    )
    required = config.baseline_runs + config.recent_runs
    if len(ordered_runs) >= required:
        baseline_ids = ordered_runs[-required : -config.recent_runs]
        recent_ids = ordered_runs[-config.recent_runs :]
        baseline_rate = sum(_failure_rate(by_run[run_id]) for run_id in baseline_ids) / len(
            baseline_ids
        )
        recent_rate = sum(_failure_rate(by_run[run_id]) for run_id in recent_ids) / len(recent_ids)
        if recent_rate - baseline_rate >= config.regression_delta:
            findings.append(
                Finding(
                    metric="cross_run_verifier_regression",
                    severity=WORTH_CONSIDERING,
                    title="Verifier failure rate regressed across recent runs",
                    fingerprint="cross_run_verifier_regression",
                    evidence={
                        "baseline_run_ids": baseline_ids,
                        "recent_run_ids": recent_ids,
                        "baseline_failure_rate": baseline_rate,
                        "recent_failure_rate": recent_rate,
                    },
                )
            )
    return findings


class LiveCrossRunRepository:  # pragma: no mutate block
    """Live relational adapter for terminal runs, events, findings, and watermark."""

    def __init__(self, engine: Engine, analyzer_handle: Any, loop_handle: Any) -> None:
        self._engine = engine
        self._analyzer_handle = analyzer_handle
        self._loop_handle = loop_handle

    def load_watermark(self) -> Watermark:
        Eq = require_platform("substrate.predicates", feature="nightly cross-run analyzer").Eq
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational

        with relational(self._analyzer_handle) as transaction:
            rows = transaction.select_rows(
                "analyzer_batch_state", where=Eq("job_name", _JOB_NAME), limit=1
            )
        if not rows:
            return Watermark()
        return Watermark(
            _as_datetime(rows[0]["watermark_finished_at"]), rows[0]["watermark_run_id"]
        )

    def terminal_runs(self) -> Sequence[dict[str, Any]]:
        In = require_platform("substrate.predicates", feature="nightly cross-run analyzer").In
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational
        Order = require_platform(
            "substrate.relational_crud", feature="nightly cross-run analyzer"
        ).Order

        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            with relational(self._loop_handle) as transaction:
                page = transaction.select_rows(
                    "loop_runs",
                    where=In("status", _TERMINAL_STATUSES),
                    order_by=(Order("finished_at"), Order("run_id")),
                    limit=1_000,
                    offset=offset,
                )
            rows.extend(page)
            if len(page) < 1_000:
                return rows
            offset += len(page)

    def has_events(self, run_id: str) -> bool:
        Eq = require_platform("substrate.predicates", feature="nightly cross-run analyzer").Eq
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational

        with relational(self._analyzer_handle) as transaction:
            return bool(
                transaction.select_rows(
                    "analyzer_events", columns=("event_id",), where=Eq("run_id", run_id), limit=1
                )
            )

    def ingest(self, run_id: str) -> None:
        from aido.analyzer.ingest import ingest_run

        ingest_run(self._engine, run_id, schema=self._analyzer_handle.schema)

    def load_events(self) -> Sequence[dict[str, Any]]:
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational
        Order = require_platform(
            "substrate.relational_crud", feature="nightly cross-run analyzer"
        ).Order

        rows: list[dict[str, Any]] = []
        offset = 0
        while True:
            with relational(self._analyzer_handle) as transaction:
                page = transaction.select_rows(
                    "analyzer_events",
                    order_by=(Order("ts"), Order("event_id")),
                    limit=1_000,
                    offset=offset,
                )
            rows.extend(page)
            if len(page) < 1_000:
                return rows
            offset += len(page)

    def persist_and_advance(
        self, findings: Sequence[Finding], watermark: Watermark, *, sweep_id: str
    ) -> None:
        Eq = require_platform("substrate.predicates", feature="nightly cross-run analyzer").Eq
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational

        with relational(self._analyzer_handle) as transaction:
            persist_findings(transaction, findings, sweep_id=sweep_id, run_id=None)
            row = {
                "job_name": _JOB_NAME,
                "watermark_finished_at": watermark.finished_at,
                "watermark_run_id": watermark.run_id,
                "updated_at": _utcnow(),
            }
            existing = transaction.select_rows(
                "analyzer_batch_state", where=Eq("job_name", _JOB_NAME), limit=1
            )
            if existing:
                transaction.update_rows(
                    "analyzer_batch_state",
                    values={key: value for key, value in row.items() if key != "job_name"},
                    where=Eq("job_name", _JOB_NAME),
                )
            else:
                transaction.insert_rows("analyzer_batch_state", [row])

    def try_acquire_batch_lock(
        self, lease_owner: str, *, now: datetime, lease_ttl: timedelta
    ) -> bool:
        predicates = require_platform("substrate.predicates", feature="nightly cross-run analyzer")
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational
        And, Eq, IsNull = predicates.And, predicates.Eq, predicates.IsNull

        try:
            with relational(self._analyzer_handle) as transaction:
                existing = transaction.select_rows(
                    "analyzer_batch_state", where=Eq("job_name", _LOCK_JOB_NAME), limit=1
                )
                if not existing:
                    transaction.insert_rows(
                        "analyzer_batch_state",
                        [
                            {
                                "job_name": _LOCK_JOB_NAME,
                                "watermark_finished_at": None,
                                "watermark_run_id": lease_owner,
                                "updated_at": now,
                            }
                        ],
                    )
                    return True
                current_owner = existing[0].get("watermark_run_id")
                updated_at = _as_datetime(existing[0].get("updated_at"))
                if current_owner is None:
                    where = And(Eq("job_name", _LOCK_JOB_NAME), IsNull("watermark_run_id"))
                elif updated_at is not None and updated_at + lease_ttl > now:
                    return False
                else:
                    where = And(
                        Eq("job_name", _LOCK_JOB_NAME),
                        Eq("watermark_run_id", current_owner),
                    )
                result = transaction.update_rows(
                    "analyzer_batch_state",
                    values={
                        "watermark_finished_at": None,
                        "watermark_run_id": lease_owner,
                        "updated_at": now,
                    },
                    where=where,
                )
                return result.rowcount > 0
        except IntegrityError:
            return False

    def release_batch_lock(self, lease_owner: str) -> None:
        predicates = require_platform("substrate.predicates", feature="nightly cross-run analyzer")
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational
        And, Eq = predicates.And, predicates.Eq

        with relational(self._analyzer_handle) as transaction:
            transaction.update_rows(
                "analyzer_batch_state",
                values={
                    "watermark_finished_at": None,
                    "watermark_run_id": None,
                    "updated_at": _utcnow(),
                },
                where=And(
                    Eq("job_name", _LOCK_JOB_NAME),
                    Eq("watermark_run_id", lease_owner),
                ),
            )

    def has_judge_attempt(self, window_key: str) -> bool:
        Eq = require_platform("substrate.predicates", feature="nightly cross-run analyzer").Eq
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational

        with relational(self._analyzer_handle) as transaction:
            rows = transaction.select_rows(
                "analyzer_batch_state", where=Eq("job_name", _JUDGE_ATTEMPT_JOB_NAME), limit=1
            )
        return bool(rows and rows[0].get("watermark_run_id") == window_key)

    def record_judge_attempt(self, window_key: str, *, now: datetime) -> None:
        Eq = require_platform("substrate.predicates", feature="nightly cross-run analyzer").Eq
        relational = require_platform(
            "substrate.relational", feature="nightly cross-run analyzer"
        ).relational

        with relational(self._analyzer_handle) as transaction:
            existing = transaction.select_rows(
                "analyzer_batch_state", where=Eq("job_name", _JUDGE_ATTEMPT_JOB_NAME), limit=1
            )
            values = {
                "watermark_finished_at": None,
                "watermark_run_id": window_key,
                "updated_at": now,
            }
            if existing:
                transaction.update_rows(
                    "analyzer_batch_state",
                    values=values,
                    where=Eq("job_name", _JUDGE_ATTEMPT_JOB_NAME),
                )
            else:
                transaction.insert_rows(
                    "analyzer_batch_state",
                    [{"job_name": _JUDGE_ATTEMPT_JOB_NAME, **values}],
                )


def _judge_window_key(prior: Watermark, target: Watermark, events: Sequence[dict[str, Any]]) -> str:
    payload = {
        "prior": [
            prior.finished_at.isoformat() if prior.finished_at is not None else None,
            prior.run_id,
        ],
        "target": [
            target.finished_at.isoformat() if target.finished_at is not None else None,
            target.run_id,
        ],
        "events": sorted(
            (
                str(event.get("event_id") or ""),
                str(event.get("run_id") or ""),
                str(event.get("ts") or ""),
            )
            for event in events
        ),
    }
    digest = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()
    return f"window:{digest[:24]}"


def _acquire_batch_lock(
    repository: Any, lease_owner: str, *, now: datetime, lease_ttl: timedelta
) -> tuple[bool, threading.Lock | None]:
    acquire = getattr(repository, "try_acquire_batch_lock", None)
    if callable(acquire):
        return bool(acquire(lease_owner, now=now, lease_ttl=lease_ttl)), None
    with _GUARD_MUTEX:
        lock = _FALLBACK_LOCKS.get(repository)
        if lock is None:
            lock = threading.Lock()
            _FALLBACK_LOCKS[repository] = lock
    return lock.acquire(blocking=False), lock


def _release_batch_lock(
    repository: Any, lease_owner: str, fallback_lock: threading.Lock | None
) -> None:
    if fallback_lock is not None:
        fallback_lock.release()
        return
    release = getattr(repository, "release_batch_lock", None)
    if callable(release):
        release(lease_owner)


def _has_judge_attempt(repository: Any, window_key: str) -> bool:
    check = getattr(repository, "has_judge_attempt", None)
    if callable(check):
        return bool(check(window_key))
    with _GUARD_MUTEX:
        return window_key in _FALLBACK_JUDGE_ATTEMPTS.get(repository, set())


def _record_judge_attempt(repository: Any, window_key: str, *, now: datetime) -> None:
    record = getattr(repository, "record_judge_attempt", None)
    if callable(record):
        record(window_key, now=now)
        return
    with _GUARD_MUTEX:
        attempts = _FALLBACK_JUDGE_ATTEMPTS.get(repository)
        if attempts is None:
            attempts = set()
            _FALLBACK_JUDGE_ATTEMPTS[repository] = attempts
        attempts.add(window_key)


def _live_repository(
    engine: Engine, analyzer_handle: Any | None, loop_handle: Any | None
):  # pragma: no mutate block
    from aido.analyzer.domain import register_analyzer_domain
    from aido.substrate_domains import SCHEMA_LOOP, _build_specs

    if loop_handle is None:
        register_domain = require_platform(
            "substrate.domains", feature="nightly cross-run analyzer"
        ).register_domain

        loop_handle = register_domain(SCHEMA_LOOP, dict(_build_specs())[SCHEMA_LOOP])
    return LiveCrossRunRepository(
        engine, analyzer_handle or register_analyzer_domain(), loop_handle
    )


def _capped_judge_sweep(
    events: list[dict], analysts: tuple[Analyst, ...], judge_call_cap: int
) -> list[Finding]:  # pragma: no mutate block
    return run_sweep(events, analysts=analysts, judge_call_cap=judge_call_cap)


def _run_judge_sweep(
    events: list[dict], analysts: tuple[Analyst, ...], *, judge_call_cap: int
) -> list[Finding]:
    """Run a capped judge sweep; a reaped sweep is never allowed to persist."""
    reaped: BackgroundReapError | None = None  # pragma: no mutate
    try:
        findings = _capped_judge_sweep(events, analysts, judge_call_cap)  # pragma: no mutate
    except BackgroundReapError as error:
        reaped = error  # pragma: no mutate
        findings = []  # pragma: no mutate
    if reaped is not None:
        logger.error("analyzer judge call reaped")  # pragma: no mutate
        raise reaped  # pragma: no mutate
    return findings


def run_nightly_batch(
    engine: Engine | None = None,
    *,
    repository: CrossRunRepository | None = None,
    analyzer_handle: Any | None = None,
    loop_handle: Any | None = None,
    config: CrossRunConfig | None = None,
    now: datetime | None = None,
    analyst: Analyst | None = None,
    analysts: tuple[Analyst, ...] | None = None,
) -> NightlyBatchResult:  # pragma: no mutate block
    """Run the nightly backstop and cross-run analysis without partial watermark progress."""
    config = config or CrossRunConfig()
    batch_now = now or _utcnow()
    lease_owner = uuid4().hex
    lock_acquired = False
    fallback_lock: threading.Lock | None = None
    try:
        if repository is None:
            if engine is None:
                raise ValueError("engine is required for the live nightly batch")
            repository = _live_repository(engine, analyzer_handle, loop_handle)
        lock_acquired, fallback_lock = _acquire_batch_lock(
            repository, lease_owner, now=batch_now, lease_ttl=config.batch_lock_ttl
        )
        if not lock_acquired:
            raise CrossRunBatchInProgressError("nightly cross-run batch is already in progress")
        prior = repository.load_watermark()
        pending = runs_after_watermark(repository.terminal_runs(), prior)
        missed_run_ids = []
        for run in pending:
            run_id = run["run_id"]
            if not repository.has_events(run_id):
                repository.ingest(run_id)
                missed_run_ids.append(run_id)
        events = window_events(repository.load_events(), config, now=now)
        findings = cross_run_findings(events, config)
        if analyst is not None and analysts is not None:
            raise ValueError("provide analyst or analysts, not both")
        judge_analysts = (
            analysts if analysts is not None else ((analyst,) if analyst is not None else ())
        )
        watermark = prior if not pending else Watermark(*_run_key(pending[-1]))
        if judge_analysts:
            window_key = _judge_window_key(prior, watermark, events)
            if _has_judge_attempt(repository, window_key):
                logger.warning(
                    "skipping nightly judge sweep; attempt already recorded for %s",
                    window_key,
                )
            else:
                _record_judge_attempt(repository, window_key, now=batch_now)
                findings.extend(
                    _run_judge_sweep(
                        events,
                        judge_analysts,
                        judge_call_cap=config.judge_call_cap,
                    )
                )
        for run_id in missed_run_ids:
            findings.extend(run_sweep([event for event in events if event.get("run_id") == run_id]))
        repository.persist_and_advance(
            findings,
            watermark,
            sweep_id=f"nightly:{uuid4().hex}",
        )
        return NightlyBatchResult(tuple(missed_run_ids), len(findings), watermark)
    except CrossRunBatchInProgressError:
        logger.warning("analyzer nightly cross-run batch already in progress")
        raise
    except MissingPlatformError as exc:
        logger.warning("analyzer nightly cross-run batch unavailable: %s", exc)
        raise CrossRunBatchError(str(exc)) from exc
    except Exception as exc:
        logger.exception("analyzer nightly cross-run batch failed")
        raise CrossRunBatchError("analyzer nightly cross-run batch failed") from exc
    finally:
        if lock_acquired and repository is not None:
            _release_batch_lock(repository, lease_owner, fallback_lock)
