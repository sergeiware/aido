"""Tests for the `aido loop` CLI core (TASK-0 T-1.2/T-1.3).

Exercises the injectable command cores (``run_loop_command`` / ``trace_command``)
with an in-memory engine + MemorySaver checkpointer + fake runner, so a full
``aido loop run`` → ``aido loop trace`` round-trip is verified without a live Agent
SDK or Postgres. Also checks the argparse wiring registers the subcommands and
that the refuse-to-start auth guard propagates through the run core.
"""

from __future__ import annotations

import argparse
import json
import time

import pytest
import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.auth import MeteredBillingHazardError
from aido.cli_loop import add_loop_subparser, run_loop_command, trace_command
from aido.loop_executor import ExecutorTurn
from aido.run_trace import ensure_schema


@pytest.fixture
def engine():
    eng = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(eng)
    return eng


@pytest.fixture
def oauth_env(monkeypatch, tmp_path):
    """A clean subscription-OAuth environment (no metered key, no provider route)."""
    for var in (
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_FOUNDRY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path / "aido-data"))
    return monkeypatch


def _fake_runner(reply="did the work"):
    def runner(prompt, *, model, system_prompt, max_turns):
        return ExecutorTurn(content=reply, model=model, backend="fake", success=True)

    return runner


def test_loop_run_persists_trace_and_completes(engine, oauth_env):
    final = run_loop_command(
        "write a haiku",
        model="sonnet",
        max_iterations=3,
        engine=engine,
        checkpointer=MemorySaver(),
        runner=_fake_runner("done"),
    )
    assert final["iteration"] == 3
    run_id = final["run_id"]

    data = trace_command(run_id, engine=engine)
    assert data["run"]["status"] == "halted"
    assert data["run"]["contract_name"] == "loop.run"
    # Each iteration emits a node + an agent_call observation.
    obs_types = [e["obs_type"] for e in data["events"]]
    assert obs_types.count("agent_call") == 3
    assert obs_types.count("node") == 3
    assert data["summary"]["outcome"] == "halted_budget"  # max-iteration cap


def test_loop_run_refuses_metered_key(engine, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-metered")
    with pytest.raises(MeteredBillingHazardError):
        run_loop_command(
            "x",
            model="sonnet",
            max_iterations=1,
            engine=engine,
            checkpointer=MemorySaver(),
            runner=_fake_runner(),
        )


def test_loop_resume_requires_existing_run(engine, oauth_env):
    with pytest.raises(ValueError, match="No loop run"):
        run_loop_command(
            "x",
            model="sonnet",
            max_iterations=1,
            run_id="nonexistent-run",
            engine=engine,
            checkpointer=MemorySaver(),
            runner=_fake_runner(),
        )


def test_trace_command_unknown_run(engine):
    with pytest.raises(ValueError, match="No loop run"):
        trace_command("nope", engine=engine)


def test_add_loop_subparser_wires_run_and_trace():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    add_loop_subparser(subparsers)

    run_args = parser.parse_args(["loop", "run", "my task", "--max-iterations", "5"])
    assert run_args.task == "my task"
    assert run_args.max_iterations == 5
    assert run_args.model is None  # resolved to sonnet at run time, not at parse time
    assert callable(run_args.func)

    trace_args = parser.parse_args(["loop", "trace", "run-123", "--json"])
    assert trace_args.run_id == "run-123"
    assert trace_args.json is True
    assert callable(trace_args.func)


# --- contract-driven runs (T-2.1/T-2.3 CLI wiring) ------------------------

_GOOD_CONTRACT = """
## Goal
Add a --json flag to `aido loop trace` emitting machine-readable JSON.

gate_policy: auto
verifier_kind: deterministic

## Exit Criteria
- When `aido loop trace <id> --json` is run, the system shall emit valid JSON. Check: `true`
"""

_BAD_CONTRACT = """
## Goal
Make it better [NEEDS CLARIFICATION: define better]

## Exit Criteria
- It should work.
"""


def test_contract_run_validates_and_executes(engine, oauth_env, tmp_path):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT)
    # deterministic verifier passes (`true` exits 0) → loop completes on iteration 1
    final = run_contract_command(
        str(path),
        engine=engine,
        checkpointer=MemorySaver(),
        executor=lambda state: {"done": False, "payload": {"last_output": "did it"}},
        verifier=lambda state: {"verifier": {"tier": 1, "verdict": "pass", "gate_policy": "auto"}},
    )
    assert final["done"] is True
    data = trace_command(final["run_id"], engine=engine)
    assert data["run"]["contract_name"] == "loop.contract"
    assert data["run"]["status"] == "completed"
    assert data["summary"]["outcome"] == "succeeded"
    summaries = list((tmp_path / "aido-data" / "devflow-terminals").glob("*.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text())["outcome"] == "succeeded"


def test_contract_run_records_verifier_failure(engine, oauth_env, tmp_path):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT)
    final = run_contract_command(
        str(path),
        cli_overrides={"max_iterations": 1},
        engine=engine,
        checkpointer=MemorySaver(),
        executor=lambda state: {"payload": {"last_output": "partial"}},
        verifier=lambda state: {"verifier": {"verdict": "fail"}},
    )
    data = trace_command(final["run_id"], engine=engine)
    assert data["run"]["status"] == "failed"
    assert data["summary"]["outcome"] == "failed_verifier"


def test_contract_run_records_token_exhaustion(engine, oauth_env, tmp_path):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT.replace("gate_policy: auto", "token_budget: 1"))
    final = run_contract_command(
        str(path),
        engine=engine,
        checkpointer=MemorySaver(),
        executor=lambda state: {"payload": {"usage": {"output_tokens": 1}}},
        verifier=lambda state: {"verifier": {"verdict": "fail"}},
    )
    data = trace_command(final["run_id"], engine=engine)
    assert data["run"]["status"] == "halted"
    assert data["summary"]["outcome"] == "halted_budget"


def test_contract_run_records_sdk_cost_exhaustion(engine, oauth_env, tmp_path):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT)
    final = run_contract_command(
        str(path),
        engine=engine,
        checkpointer=MemorySaver(),
        executor=lambda state: {
            "payload": {"budget_exhausted": True, "stop_reason": "error_max_budget_usd"}
        },
        verifier=lambda state: pytest.fail("verifier must not run after cost exhaustion"),
    )
    data = trace_command(final["run_id"], engine=engine)
    assert data["run"]["status"] == "halted"
    assert data["summary"]["outcome"] == "halted_budget"


def test_contract_run_records_wall_clock_timeout(engine, oauth_env, tmp_path):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT.replace("gate_policy: auto", "wall_clock_s: 0.001"))

    def slow_executor(state):
        time.sleep(0.01)
        return {"payload": {"last_output": "partial"}}

    final = run_contract_command(
        str(path),
        engine=engine,
        checkpointer=MemorySaver(),
        executor=slow_executor,
        verifier=lambda state: {"verifier": {"verdict": "fail"}},
    )
    data = trace_command(final["run_id"], engine=engine)
    assert data["run"]["status"] == "halted"
    assert data["summary"]["outcome"] == "halted_timeout"


def test_contract_run_refuses_underspecified(engine, tmp_path):
    from aido.cli_loop import run_contract_command
    from aido.loop_contract import ContractValidationError

    path = tmp_path / "bad.md"
    path.write_text(_BAD_CONTRACT)
    with pytest.raises(ContractValidationError):
        run_contract_command(str(path), engine=engine, checkpointer=MemorySaver())


def test_contract_run_refuses_token_budget_without_model_rate(engine, tmp_path):
    from aido.cli_loop import run_contract_command
    from aido.loop_contract import ContractValidationError

    path = tmp_path / "unknown-rate.md"
    path.write_text(
        "## Goal\nClear goal.\n\nmodel: claude-unknown-model\ntoken_budget: 1000\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    with pytest.raises(ContractValidationError, match="claude-unknown-model"):
        run_contract_command(
            str(path),
            project_root=tmp_path,
            engine=engine,
            checkpointer=MemorySaver(),
        )


def test_run_subparser_task_optional_with_contract():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    add_loop_subparser(subparsers)
    args = parser.parse_args(["loop", "run", "--contract", "c.md", "--token-budget", "5000"])
    assert args.task is None
    assert args.contract == "c.md"
    assert args.token_budget == 5000


def test_given_contract_run_when_verifier_runs_then_it_judges_this_turns_output(
    engine, oauth_env, tmp_path
):
    from aido.cli_loop import run_contract_command

    path = tmp_path / "contract.md"
    path.write_text(_GOOD_CONTRACT)
    turns = iter(["turn-1", "turn-2"])
    judged: list[str | None] = []

    def verifier(state):
        judged.append(state["payload"].get("last_output"))
        return {"verifier": {"verdict": "pass" if len(judged) == 2 else "fail"}}

    run_contract_command(
        str(path),
        engine=engine,
        checkpointer=MemorySaver(),
        executor=lambda state: {"payload": {"last_output": next(turns)}},
        verifier=verifier,
    )
    assert judged == ["turn-1", "turn-2"]
