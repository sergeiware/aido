"""Tests for three-layer loop-knob resolution (TASK-0 T-2.3, D-7).

config-default < contract < CLI override, per-knob, with partial overrides
composing rather than clobbering.
"""

from __future__ import annotations

import pytest

from aido.loop_config import LoopDefinition, resolve_loop_definition


def test_defaults_when_no_layers():
    d = resolve_loop_definition("do X")
    assert d.task == "do X"
    assert d.model == "sonnet"
    assert d.max_iterations == 10
    assert d.gate_policy == "auto"


def test_cli_beats_contract_beats_config():
    d = resolve_loop_definition(
        "do X",
        config_defaults={"model": "haiku", "max_iterations": 5, "token_budget": 1000},
        contract={"model": "sonnet", "max_iterations": 20},
        cli_overrides={"model": "opus"},
    )
    assert d.model == "opus"  # CLI wins
    assert d.max_iterations == 20  # contract beats config, no CLI value
    assert d.token_budget == 1000  # only config specified it


def test_none_in_higher_layer_does_not_clobber():
    d = resolve_loop_definition(
        "do X",
        contract={"token_budget": 5000},
        cli_overrides={"token_budget": None},  # flag not passed → must not wipe contract
    )
    assert d.token_budget == 5000


def test_partial_overrides_compose():
    d = resolve_loop_definition(
        "do X",
        contract={"model": "sonnet", "gate_policy": "human-gated", "verifier_kind": "llm_judge"},
        cli_overrides={"max_iterations": 3},
    )
    assert d.model == "sonnet"
    assert d.gate_policy == "human-gated"
    assert d.verifier_kind == "llm_judge"
    assert d.max_iterations == 3


def test_invalid_gate_policy_rejected():
    with pytest.raises(ValueError, match="gate_policy"):
        LoopDefinition(task="x", gate_policy="whenever")


def test_invalid_verifier_kind_rejected():
    with pytest.raises(ValueError, match="verifier_kind"):
        LoopDefinition(task="x", verifier_kind="vibes")


def test_empty_task_rejected():
    with pytest.raises(ValueError, match="task"):
        LoopDefinition(task="")


def test_bad_budget_and_iterations_rejected():
    with pytest.raises(ValueError, match="token_budget"):
        LoopDefinition(task="x", token_budget=0)
    with pytest.raises(ValueError, match="max_iterations"):
        LoopDefinition(task="x", max_iterations=0)
