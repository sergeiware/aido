"""TASK-0 Phase 6 T-6.2 — nightly cross-run analysis and watermark safety."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from aido.analyzer.cross_run import (
    CrossRunBatchError,
    CrossRunConfig,
    Watermark,
    cross_run_findings,
    run_nightly_batch,
)
from aido.analyzer.generative import Candidate
from aido.analyzer.sweep import run_sweep

NOW = datetime(2026, 7, 27, tzinfo=UTC)


def _event(run_id, day, outcome):
    return {
        "event_id": f"{run_id}:{day}",
        "source": "runtrace",
        "type": "verifier",
        "run_id": run_id,
        "ts": NOW - timedelta(days=day),
        "attributes": {
            "gen_ai.node.name": "verify",
            "gen_ai.verifier.tier": 1,
            "gen_ai.verifier.outcome": outcome,
        },
    }


class _Repository:
    def __init__(self, runs, events, watermark=None, *, fail_persist=False):
        self.runs = runs
        self.events = events
        self.watermark = watermark if watermark is not None else Watermark()
        self.fail_persist = fail_persist
        self.ingested = []
        self.persisted = []

    def load_watermark(self):
        return self.watermark

    def terminal_runs(self):
        return self.runs

    def has_events(self, run_id):
        return any(event.get("run_id") == run_id for event in self.events)

    def ingest(self, run_id):
        self.ingested.append(run_id)
        event = _event(run_id, 0, "fail")
        event["attributes"]["oracle_pin_mismatch"] = True
        self.events.append(event)

    def load_events(self):
        return self.events

    def persist_and_advance(self, findings, watermark, *, sweep_id):
        # Models the live repository's one transaction: a failing recommendation
        # write rolls back both staged findings and the watermark update.
        staged = list(findings)
        if self.fail_persist:
            raise RuntimeError("recommendation write failed partway through")
        self.persisted.extend(staged)
        self.watermark = watermark


def _runs():
    return [
        {"run_id": "r1", "status": "completed", "finished_at": NOW - timedelta(days=3)},
        {"run_id": "r2", "status": "completed", "finished_at": NOW - timedelta(days=2)},
        {"run_id": "r3", "status": "completed", "finished_at": NOW - timedelta(days=1)},
    ]


def test_regression_requires_multiple_runs_and_is_not_a_per_run_sweep_finding():
    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass"), _event("r3", 1, "fail")]
    config = CrossRunConfig(regression_delta=0.25)

    findings = cross_run_findings(events, config)

    assert any(finding.metric == "cross_run_verifier_regression" for finding in findings)
    assert all(not cross_run_findings([event], config) for event in events)
    assert all(
        not any(finding.metric == "cross_run_verifier_regression" for finding in run_sweep([event]))
        for event in events
    )


def test_nightly_batch_ingests_a_run_missed_by_the_per_run_trigger():
    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass")]
    repository = _Repository(_runs(), events)

    result = run_nightly_batch(repository=repository, now=NOW)

    assert result.missed_run_ids == ("r3",)
    assert repository.ingested == ["r3"]
    assert any(finding.metric == "oracle_pin_mismatch" for finding in repository.persisted)
    assert repository.watermark.run_id == "r3"


def test_failed_recommendation_write_logs_typed_error_and_preserves_watermark(caplog):
    prior = Watermark(NOW - timedelta(days=4), "before")
    repository = _Repository(_runs(), [_event("r1", 3, "pass")], prior, fail_persist=True)

    with caplog.at_level(logging.ERROR), pytest.raises(CrossRunBatchError):
        run_nightly_batch(repository=repository, now=NOW)

    assert repository.watermark == prior
    assert "analyzer nightly cross-run batch failed" in caplog.text


def test_retry_after_persist_failure_does_not_reinvoke_judge_for_same_window():
    prior = Watermark(NOW - timedelta(days=4), "before")
    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass"), _event("r3", 1, "fail")]
    repository = _Repository(_runs(), events, prior, fail_persist=True)
    judge_calls = 0

    def analyst(_events):
        nonlocal judge_calls
        judge_calls += 1
        return [
            Candidate(
                "judge finding",
                "advisory",
                0.8,
                evidence_event_ids=("r3:1",),
            )
        ]

    with pytest.raises(CrossRunBatchError):
        run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    assert judge_calls == 1
    assert repository.watermark == prior

    repository.fail_persist = False
    result = run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    assert judge_calls == 1
    assert result.watermark.run_id == "r3"
    assert repository.watermark.run_id == "r3"


def test_new_window_after_prior_judge_attempt_still_invokes_judge():
    prior = Watermark(NOW - timedelta(days=4), "before")
    runs = _runs()
    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass"), _event("r3", 1, "fail")]
    repository = _Repository(runs, events, prior, fail_persist=True)
    judge_calls = 0

    def analyst(_events):
        nonlocal judge_calls
        judge_calls += 1
        return [
            Candidate(
                "judge finding",
                "advisory",
                0.8,
                evidence_event_ids=("r3:1",),
            )
        ]

    with pytest.raises(CrossRunBatchError):
        run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    repository.fail_persist = False
    run_nightly_batch(repository=repository, analyst=analyst, now=NOW)
    assert judge_calls == 1

    runs.append({"run_id": "r4", "status": "completed", "finished_at": NOW})
    events.append(_event("r4", 0, "fail"))
    result = run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    assert judge_calls == 2
    assert result.watermark.run_id == "r4"


def test_concurrent_nightly_batch_refuses_overlap_without_double_spending_judge():
    from aido.analyzer.cross_run import CrossRunBatchInProgressError

    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass"), _event("r3", 1, "fail")]
    repository = _Repository(_runs(), events)
    entered = threading.Event()
    release = threading.Event()
    judge_calls = 0

    def slow_analyst(_events):
        nonlocal judge_calls
        judge_calls += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return [
            Candidate(
                "judge finding",
                "advisory",
                0.8,
                evidence_event_ids=("r3:1",),
            )
        ]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run_nightly_batch, repository=repository, analyst=slow_analyst, now=NOW
        )
        try:
            assert entered.wait(timeout=5.0)
            with pytest.raises(CrossRunBatchInProgressError):
                run_nightly_batch(repository=repository, analyst=slow_analyst, now=NOW)
        finally:
            release.set()
        result = future.result(timeout=5.0)

    assert result.watermark.run_id == "r3"
    assert judge_calls == 1
    assert repository.watermark.run_id == "r3"


def test_durable_repository_hooks_persist_attempt_before_judge_and_release_lock_on_failure():
    from aido.analyzer.cross_run import CrossRunBatchInProgressError

    class _DurableRepository(_Repository):
        def __init__(self, runs, events, watermark=None, *, fail_persist=False):
            super().__init__(runs, events, watermark, fail_persist=fail_persist)
            self.active_owner: str | None = None
            self.attempts: set[str] = set()
            self.events_log: list[str] = []

        def try_acquire_batch_lock(self, lease_owner, *, now, lease_ttl):
            if self.active_owner is not None:
                return False
            self.active_owner = lease_owner
            self.events_log.append("acquire")
            return True

        def release_batch_lock(self, lease_owner):
            if self.active_owner == lease_owner:
                self.active_owner = None
                self.events_log.append("release")

        def has_judge_attempt(self, window_key):
            return window_key in self.attempts

        def record_judge_attempt(self, window_key, *, now):
            self.attempts.add(window_key)
            self.events_log.append("record_attempt")

    prior = Watermark(NOW - timedelta(days=4), "before")
    events = [_event("r1", 3, "pass"), _event("r2", 2, "pass"), _event("r3", 1, "fail")]
    repository = _DurableRepository(_runs(), events, prior, fail_persist=True)
    judge_calls = 0

    def analyst(_events):
        nonlocal judge_calls
        judge_calls += 1
        repository.events_log.append("judge")
        with pytest.raises(CrossRunBatchInProgressError):
            run_nightly_batch(repository=repository, analyst=analyst, now=NOW)
        return [
            Candidate(
                "judge finding",
                "advisory",
                0.8,
                evidence_event_ids=("r3:1",),
            )
        ]

    with pytest.raises(CrossRunBatchError):
        run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    assert repository.active_owner is None
    assert repository.events_log == ["acquire", "record_attempt", "judge", "release"]
    assert judge_calls == 1

    repository.fail_persist = False
    result = run_nightly_batch(repository=repository, analyst=analyst, now=NOW)

    assert result.watermark.run_id == "r3"
    assert judge_calls == 1
    assert repository.active_owner is None
