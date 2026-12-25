"""TASK-0 Phase 6 T-6.1 — off-path terminal-run analyzer triggering."""

from __future__ import annotations

import logging

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aido.analyzer.trigger import enqueue_analyzer_pass
from aido.run_trace import RunTrace


class _ImmediateThread:
    """Thread stand-in: execute the queued target only when ``start`` is called."""

    def __init__(self, *, target, daemon, name):
        self.target = target
        self.daemon = daemon
        self.name = name
        self.started = False

    def start(self):
        self.started = True
        self.target()


def _engine():
    return create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )


def test_terminal_hook_enqueues_only_after_outcome_is_recorded():
    engine = _engine()
    observed = []

    def hook(run_id, hook_engine):
        observed.append((run_id, RunTrace(hook_engine, ensure=False).get_run(run_id)["status"]))

    trace = RunTrace(engine, terminal_outcome_hook=hook)
    run_id = trace.start_run("trigger-run", "test")
    trace.finish_run(run_id, "completed")

    assert observed == [(run_id, "completed")]


def test_analyzer_failure_is_logged_and_never_reaches_terminal_outcome(caplog):
    engine = _engine()
    trace = RunTrace(
        engine,
        terminal_outcome_hook=lambda run_id, hook_engine: enqueue_analyzer_pass(
            run_id,
            hook_engine,
            analyzer_pass=lambda _run_id, _engine: (_ for _ in ()).throw(RuntimeError("boom")),
            thread_factory=_ImmediateThread,
        ),
    )
    run_id = trace.start_run("failure-run", "test")

    with caplog.at_level(logging.ERROR):
        trace.finish_run(run_id, "completed")

    assert trace.get_run(run_id)["status"] == "completed"
    assert "analyzer per-run pass failed" in caplog.text
