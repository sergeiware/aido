"""Tests for the loop-owned RunTrace lifecycle (TASK-0 T-1.5).

The write-refusal guard (refuse to start a run under substrate disk pressure) and
the distilled_projection backstop (idempotently distil runs that crashed before
run-completion distillation). Both are loop-owned and independent of the shared retention
substrate engine.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.cli_loop import run_loop_command
from aido.loop_executor import ExecutorTurn
from aido.loop_retention import (
    WriteRefusedError,
    check_write_refusal,
    distilled_projection,
    runs_missing_summary,
)
from aido.run_trace import RunTrace, ensure_schema, new_run_id


class _Health:
    def __init__(self, refused, reason=""):
        self._refused = refused
        self._reason = reason

    def write_refused(self):
        return self._refused, self._reason


def _engine():
    eng = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(eng)
    return eng


# --- write-refusal guard ---------------------------------------------------


def test_check_write_refusal_none_surface_is_noop():
    check_write_refusal(None)  # no substrate signal wired → allowed


def test_check_write_refusal_allows_when_not_refused():
    check_write_refusal(_Health(False))


def test_check_write_refusal_raises_when_refused():
    with pytest.raises(WriteRefusedError, match="disk"):
        check_write_refusal(_Health(True, "disk at floor"))


def test_run_refuses_to_start_under_write_refusal(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    engine = _engine()

    def runner(prompt, *, model, system_prompt, max_turns):
        return ExecutorTurn(content="x", model=model, backend="fake", success=True)

    with pytest.raises(WriteRefusedError):
        run_loop_command(
            "x",
            model="sonnet",
            max_iterations=1,
            engine=engine,
            checkpointer=MemorySaver(),
            runner=runner,
            health=_Health(True, "floored"),
        )
    # nothing was written — the run never started
    assert runs_missing_summary(engine) == []


# --- distilled_projection backstop -----------------------------------------


def test_distilled_projection_distils_crashed_run():
    engine = _engine()
    trace = RunTrace(engine)
    # a run that appended events but never finished/distilled (crash mid-flight)
    run_id = new_run_id()
    trace.start_run(run_id, "loop.run")
    trace.append(run_id, "verifier", "tier-1:pass", attributes={"verdict": "pass"})
    trace.append(run_id, "autonomy_decision", "auto", attributes={})

    assert runs_missing_summary(engine) == [run_id]
    n = distilled_projection(trace)
    assert n == 1
    # now the summary exists and reflects the events
    summary = trace.get_summary(run_id)
    assert summary is not None
    assert summary["verifier_pass_count"] == 1
    # idempotent — a second pass distils nothing new
    assert distilled_projection(trace) == 0


def test_distilled_projection_skips_already_summarised():
    engine = _engine()
    trace = RunTrace(engine)
    run_id = new_run_id()
    trace.start_run(run_id, "loop.run")
    trace.append(run_id, "node", "iter-1", attributes={})
    trace.finish_run(run_id, "completed", summary={"outcome": "completed"})

    assert run_id not in runs_missing_summary(engine)
    assert distilled_projection(trace) == 0


@pytest.mark.requires_platform_integration
def test_default_write_guard_uses_substrate_capacity_check(monkeypatch):
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://unused/db")
    with patch("example_platform.substrate.disk_guard.require_write_capacity") as require_capacity:
        check_write_refusal(None)
    require_capacity.assert_called_once_with()


def test_retention_projection_accepts_substrate_callback_signature():
    conn = MagicMock()
    assert distilled_projection(conn, "loop", "loop_events_p202607") is None
    sql = conn.exec_driver_sql.call_args.args[0]
    assert 'FROM "loop"."loop_events_p202607"' in sql
    assert 'INSERT INTO "loop".loop_run_summaries' in sql
