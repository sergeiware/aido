"""Phase-1 contract, resolution, terminal, and TASK-0 acceptance coverage."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from aido.devflow_config import (
    CONFIG_LAYERS,
    DEVFLOW_SCHEMA_VERSION,
    DevflowConfigError,
    resolve_actor_spec,
    resolve_devflow_config,
    start_resolved_run,
    validate_devflow_document,
)
from aido.devflow_terminals import (
    TerminalAlreadyRecordedError,
    TerminalOutcome,
    TerminalRecorder,
    record_reviewer_output,
    terminal_for_cap,
)
from aido.families import MODEL_FAMILY_REGISTRY, Family, resolve_family
from aido.loop_config import LoopDefinition
from aido.loop_contract import parse_contract, validate_contract
from aido.loop_runner import run_contract_loop


def _document() -> dict:
    return {
        "schema_version": DEVFLOW_SCHEMA_VERSION,
        "bounds": {"token_budget": 100, "wall_clock_s": 60},
        "merge": {"protected_branch": "human_gate"},
        "stages": {
            "implement": {
                "timeout": 30,
                "verifier": "pytest -q",
                "actor": {
                    "role": "implementer",
                    "executor": "codex-cli",
                    "provider_family": "claude",
                    "model": "sonnet",
                    "effort": "high",
                    "capabilities": ["shell"],
                    "selection": "pinned",
                    "fallbacks": [],
                },
            }
        },
    }


def test_schema_reports_every_failure_with_full_path() -> None:
    document = _document()
    document["unknown"] = True
    document["bounds"].pop("token_budget")
    document["bounds"].pop("wall_clock_s")
    document["stages"]["implement"]["timeout"] = 61
    document["stages"]["implement"].pop("verifier")
    document["stages"]["implement"]["actor"]["effort"] = "maximum"
    document["stages"]["implement"]["unexpected"] = True

    problems = validate_devflow_document(document)

    paths = {problem.path for problem in problems}
    assert {
        "unknown",
        "bounds.token_budget",
        "bounds.wall_clock_s",
        "stages.implement.verifier",
    } <= paths
    assert "stages.implement.actor.effort" in paths
    assert "stages.implement.unexpected" in paths
    timed = _document()
    timed["stages"]["implement"]["timeout"] = 61
    assert "stages.implement.timeout" in {
        problem.path for problem in validate_devflow_document(timed)
    }


def test_markdown_contract_round_trips_full_d14_surface() -> None:
    contract = parse_contract(
        "## Goal\nShip it.\n\n## Exit Criteria\n"
        "- When tests run, the system shall pass. Check: `pytest -q`\n\n"
        "## Bounds\n```yaml\ntoken_budget: 100\nwall_clock_s: 60\n```\n\n"
        "## Stages\n```yaml\ndeterministic_renderer:\n  timeout: 30\n"
        "  verifier: pytest -q\n  budget: 50\n  oracle_pins: [tests/render.py]\n"
        "  human_gates: [review, publish]\n```\n\n"
        "## Terminals\n```yaml\n- blocked\n- no_change_needed\n```\n"
    )
    assert validate_contract(contract).ok
    resolved = resolve_devflow_config(task_contract=contract.devflow)
    assert resolved.values["stages"]["deterministic_renderer"]["budget"] == 50
    assert resolved.values["stages"]["deterministic_renderer"]["oracle_pins"] == ["tests/render.py"]
    assert resolved.values["terminals"] == ["blocked", "no_change_needed"]


def test_markdown_round_trip_names_missing_verifier_field() -> None:
    contract = parse_contract(
        "## Goal\nShip it.\n\n## Exit Criteria\n"
        "- When tests run, the system shall pass. Check: `pytest -q`\n\n"
        "## Bounds\ntoken_budget: 100\nwall_clock_s: 60\n\n"
        "## Stages\nrenderer:\n  timeout: 30\n"
    )
    assert "stages.renderer.verifier" in "\n".join(validate_contract(contract).problems)


def test_six_layers_keep_leaf_provenance_and_exact_models() -> None:
    document = _document()
    resolved = resolve_devflow_config(
        defaults=document,
        preset={"stages": {"implement": {"actor": {"effort": "medium"}}}},
        profile={"stages": {"implement": {"actor": {"executor": "gemini"}}}},
        repository_policy={"merge": {"protected_branch": "human_gate"}},
        task_contract={"stages": {"implement": {"timeout": 40}}},
        cli_override={"stages": {"implement": {"actor": {"effort": "high"}}}},
        preset_name="balanced",
        preset_version="1",
        capability_registry_version="test-registry-v1",
    )
    assert resolved.values["stages"]["implement"]["actor"]["executor"] == "gemini"
    assert resolved.sources["stages.implement.actor.effort"] == "cli_override"
    assert resolved.preset_name == "balanced"
    assert resolved.sources["bounds.token_budget"] == "defaults"
    assert resolved.sources["stages.implement.actor.capabilities"] == "defaults"
    assert resolved.model_aliases == {"implement": "sonnet"}
    assert resolved.resolved_models == {"implement": "claude-sonnet-4-6"}
    assert resolved.config_hash


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("sonnet", "claude-sonnet-4-6"),
        ("flash", "gemini-3-flash-preview"),
        ("codex:review", None),
    ],
)
def test_snapshot_model_ids_are_exact_or_explicitly_unresolved(alias, expected) -> None:
    document = _document()
    document["stages"]["implement"]["actor"]["model"] = alias
    document["stages"]["implement"]["actor"]["provider_family"] = "auto"
    resolved = resolve_devflow_config(defaults=document)
    assert resolved.model_aliases == {"implement": alias}
    assert resolved.resolved_models == {"implement": expected}


@pytest.mark.parametrize(
    "alias", [*MODEL_FAMILY_REGISTRY, *(f"api:{model}" for model in MODEL_FAMILY_REGISTRY)]
)
def test_snapshot_never_records_registered_alias_as_exact_model_id(alias: str) -> None:
    document = _document()
    document["stages"]["implement"]["actor"]["model"] = alias
    document["stages"]["implement"]["actor"]["provider_family"] = "auto"

    resolved = resolve_devflow_config(defaults=document)

    assert resolved.model_aliases == {"implement": alias}
    assert resolved.resolved_models["implement"] != alias


@pytest.mark.parametrize("layer", CONFIG_LAYERS)
def test_every_layer_rejects_unsafe_protected_branch_merge(layer: str) -> None:
    arguments = {"defaults": _document(), layer: {"merge": {"protected_branch": "auto"}}}
    with pytest.raises(DevflowConfigError, match=rf"{layer}\.merge\.protected_branch"):
        resolve_devflow_config(**arguments)


def test_actor_axes_are_independent_and_model_uses_real_family_resolver() -> None:
    actor = resolve_actor_spec(
        {
            "role": "reviewer",
            "executor": "codex-cli",
            "provider_family": "claude",
            "model": "sonnet",
            "effort": "high",
            "capabilities": [],
            "selection": "pinned",
            "fallbacks": [],
        }
    )
    assert actor.executor == "codex-cli"
    assert actor.provider_family is resolve_family("sonnet") is Family.CLAUDE
    with pytest.raises(DevflowConfigError, match="unregistered family 'unknown'"):
        resolve_actor_spec({"provider_family": "unknown", "model": "auto"})
    with pytest.raises(DevflowConfigError, match="unsupported for model 'pro'"):
        resolve_actor_spec({"provider_family": "gemini", "model": "pro", "effort": "minimal"})
    with pytest.raises(DevflowConfigError, match="stable tier alias"):
        resolve_actor_spec({"model": "claude-sonnet-4-6"})


@pytest.mark.parametrize("family", Family)
def test_every_advertised_provider_family_resolves(family: Family) -> None:
    assert resolve_actor_spec({"provider_family": family.value}).provider_family is family


def test_fallbacks_preserve_capabilities_at_every_depth() -> None:
    with pytest.raises(
        DevflowConfigError, match=r"actor\.fallbacks\.0\.fallbacks\.0\.capabilities"
    ):
        resolve_actor_spec(
            {
                "model": "sonnet",
                "capabilities": ["shell"],
                "fallbacks": [
                    {
                        "model": "flash",
                        "capabilities": ["shell"],
                        "fallbacks": [{"model": "codex:review", "capabilities": []}],
                    }
                ],
            }
        )


def test_required_family_independence_rejects_same_family_fallback() -> None:
    with pytest.raises(DevflowConfigError, match=r"actor\.fallbacks\.0\.provider_family.*claude"):
        resolve_actor_spec(
            {
                "model": "sonnet",
                "independence": "different-family-required",
                "fallbacks": [{"model": "haiku"}],
            }
        )


def test_fallback_cannot_weaken_required_family_independence() -> None:
    with pytest.raises(
        DevflowConfigError, match=r"actor\.fallbacks\.0\.independence.*cannot weaken"
    ):
        resolve_actor_spec(
            {
                "model": "sonnet",
                "independence": "different-family-required",
                "fallbacks": [{"model": "flash", "independence": "none"}],
            }
        )


def test_snapshot_is_written_before_side_effect() -> None:
    class Trace:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def start_run(self, *args, **kwargs):
            self.calls.append("persist")
            assert kwargs["config"]["config_hash"]

    trace = Trace()
    resolved = resolve_devflow_config(defaults=_document())
    start_resolved_run(
        trace, "r", "contract", resolved, first_side_effect=lambda: trace.calls.append("effect")
    )
    assert trace.calls == ["persist", "effect"]


def test_terminal_recorder_is_closed_durable_and_fail_closed(tmp_path) -> None:
    recorder = TerminalRecorder("reviewer-run", tmp_path / "run-summary.json")
    outcome = record_reviewer_output(["not json", "[]"], recorder, max_infrastructure_retries=1)
    assert outcome is TerminalOutcome.FAILED_REVIEWER
    artifact = json.loads((tmp_path / "run-summary.json").read_text())
    assert artifact["outcome"] == "failed_reviewer"
    assert set(artifact) >= {
        "run_id",
        "resolved_models",
        "config_hash",
        "stages",
        "actors",
        "decisions",
        "findings",
        "side_effects",
        "budgets",
    }
    with pytest.raises(TerminalAlreadyRecordedError):
        recorder.record(TerminalOutcome.SUCCEEDED)


def test_budget_exhaustion_records_halted_budget_never_success(tmp_path) -> None:
    recorder = TerminalRecorder("budget-run", tmp_path / "summary.json")
    final = run_contract_loop(
        LoopDefinition(task="x", token_budget=1),
        run_id="budget-run",
        executor=lambda state: {"payload": {"usage": {"output_tokens": 1}}},
        verifier=lambda state: {"verifier": {"verdict": "fail"}},
        terminal_recorder=recorder,
    )
    assert final["done"] is True
    assert recorder.summary is not None
    assert recorder.summary.outcome is TerminalOutcome.HALTED_BUDGET
    assert terminal_for_cap("cost") is TerminalOutcome.HALTED_BUDGET
    assert terminal_for_cap("wall_time") is TerminalOutcome.HALTED_TIMEOUT


def test_two_recorders_cannot_record_contradictory_terminals(tmp_path) -> None:
    artifact = tmp_path / "one-summary.json"
    first = TerminalRecorder("one-run", artifact)
    second = TerminalRecorder("one-run", artifact)
    summary = first.record(
        TerminalOutcome.SUCCEEDED,
        resolved_models={"implement": "claude-sonnet-concrete"},
        config_hash="abc123",
    )
    assert summary.run_id == "one-run"
    assert summary.resolved_models == {"implement": "claude-sonnet-concrete"}
    assert summary.config_hash == "abc123"
    with pytest.raises(TerminalAlreadyRecordedError, match="already recorded 'succeeded'"):
        second.record(TerminalOutcome.CANCELLED)


def test_terminal_uniqueness_survives_fresh_python_processes(tmp_path) -> None:
    store = tmp_path / "terminal-store"
    code = """
from aido.devflow_terminals import TerminalOutcome, TerminalRecorder
import sys
TerminalRecorder("cross-process-run", sys.argv[2], store_dir=sys.argv[1]).record(
    TerminalOutcome(sys.argv[3])
)
"""
    first = subprocess.run(
        [sys.executable, "-c", code, str(store), str(tmp_path / "first.json"), "succeeded"],
        check=False,
        capture_output=True,
        text=True,
    )
    second = subprocess.run(
        [sys.executable, "-c", code, str(store), str(tmp_path / "second.json"), "cancelled"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert first.returncode == 0, first.stderr
    assert second.returncode != 0
    assert "already has a durable terminal" in second.stderr
    assert (tmp_path / "first.json").exists()
    assert not (tmp_path / "second.json").exists()


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda doc: doc["bounds"].update(token_budget=True), "bounds.token_budget"),
        (lambda doc: doc["bounds"].update(wall_clock_s=True), "bounds.wall_clock_s"),
        (lambda doc: doc["bounds"].update(cost_budget=-1), "bounds.cost_budget"),
        (lambda doc: doc["bounds"].update(rework_budget=0), "bounds.rework_budget"),
        (lambda doc: doc["stages"]["implement"].update(timeout=True), "stages.implement.timeout"),
        (
            lambda doc: doc["stages"]["implement"].update(max_attempts=0),
            "stages.implement.max_attempts",
        ),
        (
            lambda doc: doc["stages"]["implement"].update(human_gates="review"),
            "stages.implement.human_gates",
        ),
        (
            lambda doc: doc["stages"]["implement"].update(enabled="yes"),
            "stages.implement.enabled",
        ),
        (
            lambda doc: doc["stages"]["implement"].update(verifier=[]),
            "stages.implement.verifier",
        ),
    ],
)
def test_schema_rejects_invalid_bounded_controls(mutate, expected_path: str) -> None:
    document = _document()
    mutate(document)
    assert expected_path in {problem.path for problem in validate_devflow_document(document)}


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda doc: doc["bounds"].update(token_budget=0.5), "bounds.token_budget"),
        (lambda doc: doc["bounds"].update(rework_budget=0.5), "bounds.rework_budget"),
    ],
)
def test_schema_rejects_fractional_count_budgets(mutate, expected_path: str) -> None:
    document = _document()
    mutate(document)
    assert expected_path in {problem.path for problem in validate_devflow_document(document)}


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda doc: doc["bounds"].update(wall_clock_s=float("inf")), "bounds.wall_clock_s"),
        (lambda doc: doc["bounds"].update(cost_budget=float("inf")), "bounds.cost_budget"),
        (
            lambda doc: doc["stages"]["implement"].update(timeout=float("inf")),
            "stages.implement.timeout",
        ),
        (
            lambda doc: doc["stages"]["implement"].update(budget=float("inf")),
            "stages.implement.budget",
        ),
        (lambda doc: doc["bounds"].update(wall_clock_s=float("-inf")), "bounds.wall_clock_s"),
    ],
)
def test_schema_rejects_infinite_bounds(mutate, expected_path: str) -> None:
    document = _document()
    mutate(document)
    assert expected_path in {problem.path for problem in validate_devflow_document(document)}


@pytest.mark.parametrize(
    ("mutate", "expected_path"),
    [
        (lambda doc: doc["bounds"].update(wall_clock_s=float("nan")), "bounds.wall_clock_s"),
        (lambda doc: doc["bounds"].update(cost_budget=float("nan")), "bounds.cost_budget"),
        (
            lambda doc: doc["stages"]["implement"].update(timeout=float("nan")),
            "stages.implement.timeout",
        ),
        (
            lambda doc: doc["stages"]["implement"].update(budget=float("nan")),
            "stages.implement.budget",
        ),
    ],
)
def test_schema_rejects_nan_bounds(mutate, expected_path: str) -> None:
    document = _document()
    mutate(document)
    assert expected_path in {problem.path for problem in validate_devflow_document(document)}


def test_terminal_enum_has_exactly_thirteen_outcomes() -> None:
    # TASK-0 D-2 (ratified): the audit-loop adapter extends this enum rather
    # than defining a parallel one -- these 4 additions are its terminal vocabulary.
    assert len(TerminalOutcome) == 13
    assert {item.value for item in TerminalOutcome} == {
        "succeeded",
        "needs_human",
        "failed_verifier",
        "failed_reviewer",
        "halted_budget",
        "halted_timeout",
        "halted_stagnation",
        "halted_scope",
        "cancelled",
        "converged",
        "halted_fingerprint",
        "halted_infrastructure",
        "needs_human_decision",
    }
