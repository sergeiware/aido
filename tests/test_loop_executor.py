"""Tests for the Agent SDK executor node (TASK-0 Phase 1 / T-1.2).

Behavioral tests of the four T-1.2 ACs, exercised without a live Agent SDK by
injecting a fake :class:`~aido.loop_executor.Runner`:

1. A node typed "agent_sdk" resolves its model from config/the registry (not a
   hardcoded model) and runs a turn.
2. Auth route is selected from the machine-profile environment: a provider route
   (``CLAUDE_CODE_USE_*``) on work machines, the Max OAuth login on the personal
   harness.
3. A bare ``ANTHROPIC_API_KEY`` with no provider route refuses to start.
4. No OAuth token and no provider route fails fast.

The executor also drives the durable loop spine end-to-end (via a fake runner),
proving the T-1.1 ``NodeFn`` seam and the T-1.2 executor compose.
"""

from __future__ import annotations

import pytest
import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.aido_config import METERED_PROFILE
from aido.auth import AuthConfigError, AuthRoute, MeteredBillingHazardError, resolve_auth
from aido.families import Family
from aido.loop_executor import (
    ExecutorTurn,
    make_agent_sdk_executor,
    normalize_sdk_budget_exhaustion,
    resolve_executor_model,
)
from aido.loop_graph import run_loop
from aido.run_trace import RunTrace, new_run_id

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# The full set of env vars the auth resolver reads, so each test starts clean
# regardless of the host environment (a dev machine may have a provider route or
# a metered key set — the tests must not depend on that).
_AUTH_ENV = (
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_FOUNDRY",
    "AIDO_MACHINE_ID",
    "CLAUDE_CLI",
)


@pytest.fixture
def clean_auth_env(monkeypatch):
    """Clear all auth-relevant env vars; return the monkeypatch for per-test setup."""
    for var in _AUTH_ENV:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return RunTrace(engine)


def _fake_runner(reply="ok", *, done_after=None, calls=None):
    """A fake Runner: records calls and returns a canned ExecutorTurn."""

    def runner(prompt, *, model, system_prompt, max_turns):
        if calls is not None:
            calls.append({"prompt": prompt, "model": model, "max_turns": max_turns})
        return ExecutorTurn(content=reply, model=model, backend="fake", success=True)

    return runner


# ---------------------------------------------------------------------------
# AC-2 / AC-4 — auth route selected from the machine-profile environment
# ---------------------------------------------------------------------------


def test_provider_route_selected_from_env(clean_auth_env):
    """A CLAUDE_CODE_USE_* flag → PROVIDER route (the work-machine path)."""
    clean_auth_env.setenv("CLAUDE_CODE_USE_VERTEX", "1")
    assert (
        resolve_auth(
            Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
        ).route
        is AuthRoute.PROVIDER
    )


def test_provider_route_survives_metered_key(clean_auth_env):
    """A provider route makes the SDK ignore ANTHROPIC_API_KEY — so it is safe."""
    clean_auth_env.setenv("CLAUDE_CODE_USE_FOUNDRY", "true")
    clean_auth_env.setenv("ANTHROPIC_API_KEY", "sk-should-be-ignored")
    assert (
        resolve_auth(
            Family.CLAUDE, model="sonnet", endpoint="messages", profile=METERED_PROFILE
        ).route
        is AuthRoute.PROVIDER
    )


def test_oauth_route_from_token(clean_auth_env):
    """A CLAUDE_CODE_OAUTH_TOKEN → SUBSCRIPTION_OAUTH (the personal harness)."""
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    assert (
        resolve_auth(
            Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli"
        ).route
        is AuthRoute.SUBSCRIPTION_OAUTH
    )


def test_oauth_route_from_claude_cli_on_path(clean_auth_env, tmp_path):
    """A logged-in `claude` CLI on PATH signals a reusable OAuth login."""
    fake_cli = tmp_path / "claude"
    fake_cli.write_text("#!/bin/sh\n")
    fake_cli.chmod(0o755)
    clean_auth_env.setenv("CLAUDE_CLI", str(fake_cli))
    assert (
        resolve_auth(
            Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli"
        ).route
        is AuthRoute.SUBSCRIPTION_OAUTH
    )


def test_no_auth_configured_fails_fast(clean_auth_env):
    """No OAuth token and no provider route → machine-profile config error."""
    # Point CLAUDE_CLI at a non-existent binary so shutil.which returns None.
    clean_auth_env.setenv("CLAUDE_CLI", "/nonexistent/claude-binary")
    with pytest.raises(AuthConfigError):
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")


# ---------------------------------------------------------------------------
# AC-3 — the metered-billing hazard (refuse to start)
# ---------------------------------------------------------------------------


def test_bare_metered_key_refuses_to_start(clean_auth_env):
    """A raw ANTHROPIC_API_KEY with no provider route refuses (RQ3a hazard)."""
    clean_auth_env.setenv("ANTHROPIC_API_KEY", "sk-metered")
    with pytest.raises(MeteredBillingHazardError):
        resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")


def test_make_executor_refuses_to_start_on_metered_key(clean_auth_env):
    """The refuse-to-start guard fires at executor build time, before any run."""
    clean_auth_env.setenv("ANTHROPIC_API_KEY", "sk-metered")
    with pytest.raises(MeteredBillingHazardError):
        make_agent_sdk_executor(model="sonnet", runner=_fake_runner())


# ---------------------------------------------------------------------------
# AC-1 — model resolved from the registry (not hardcoded), turn runs
# ---------------------------------------------------------------------------


def test_model_resolution_rejects_empty():
    with pytest.raises(ValueError):
        resolve_executor_model("")


def test_model_resolution_resolves_alias():
    # "opus" resolves to a concrete claude-opus id via the shared alias table —
    # config-driven, not hardcoded in the executor.
    resolved = resolve_executor_model("opus")
    assert resolved.startswith("claude-opus")


def test_executor_runs_turn_with_resolved_model(clean_auth_env):
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    calls: list[dict] = []
    executor = make_agent_sdk_executor(model="opus", runner=_fake_runner("hi", calls=calls))

    update = executor({"run_id": "r1", "payload": {"prompt": "do the thing"}})

    assert calls and calls[0]["prompt"] == "do the thing"
    assert calls[0]["model"].startswith("claude-opus")  # resolved, not "opus"
    assert update["payload"]["last_output"] == "hi"
    assert update["done"] is False  # Phase-1 default: bounded by max_iterations


def test_executor_appends_agent_call_observation(clean_auth_env):
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "loop-executor-test")
    executor = make_agent_sdk_executor(model="sonnet", trace=trace, runner=_fake_runner())

    executor({"run_id": run_id, "payload": {"prompt": "x"}})

    events = trace.get_events(run_id)
    kinds = [e.obs_type for e in events]
    assert "agent_call" in kinds


def test_done_detector_stops_the_loop(clean_auth_env):
    """The Phase-2 done-detector seam ends the loop when it returns True."""
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")

    def stop_after_two(turn, state):
        return int(state.get("iteration", 0)) >= 1  # state pre-increment → stops at iter 2

    executor = make_agent_sdk_executor(
        model="sonnet",
        runner=_fake_runner(),
        done_detector=stop_after_two,
    )
    final = run_loop(executor, run_id=new_run_id(), max_iterations=10, checkpointer=MemorySaver())
    assert final["done"] is True
    assert final["iteration"] == 2  # stopped early, well short of max_iterations


def test_executor_drives_durable_spine_end_to_end(clean_auth_env):
    """T-1.1 spine + T-1.2 executor compose: a fake-runner loop runs to max_iterations."""
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")
    calls: list[dict] = []
    executor = make_agent_sdk_executor(model="sonnet", runner=_fake_runner("step", calls=calls))
    final = run_loop(executor, run_id=new_run_id(), max_iterations=3, checkpointer=MemorySaver())
    assert final["iteration"] == 3
    assert len(calls) == 3
    assert final["payload"]["last_output"] == "step"


def test_installed_sdk_budget_result_is_normalized():
    class ResultFixture:
        subtype = "error_max_budget_usd"

    assert normalize_sdk_budget_exhaustion(ResultFixture()) is True
    assert normalize_sdk_budget_exhaustion({"subtype": "success"}) is False


def test_executor_marks_real_sdk_budget_stop_reason(clean_auth_env):
    clean_auth_env.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-abc")

    def exhausted(prompt, *, model, system_prompt, max_turns):
        return ExecutorTurn(
            content="partial",
            model=model,
            backend="claude-agent-sdk",
            success=False,
            stop_reason="error_max_budget_usd",
        )

    result = make_agent_sdk_executor(model="sonnet", runner=exhausted)({"run_id": "r"})
    assert result["done"] is True
    assert result["payload"]["budget_exhausted"] is True
