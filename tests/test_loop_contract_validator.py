"""Tests for the task-contract ambiguity-gate validator (TASK-0 T-2.1).

The gate must reject a deliberately-underspecified contract (clarification marker,
ambiguous goal, or an exit-criterion with no machine verifier) and accept a
well-formed one where every criterion names a trigger, an outcome, and a check.
"""

from __future__ import annotations

from aido.loop_contract import (
    ExitCriterion,
    TaskContract,
    contract_to_knobs,
    parse_contract,
    validate_contract,
)

_GOOD = """
## Goal
Add a --json flag to `aido loop trace` that emits the run as machine-readable JSON.

## Scope
Only the trace subcommand. No change to run semantics.

## Exit Criteria
- When `aido loop trace <id> --json` is run, the system shall emit valid JSON. Check: `pytest tests/test_cli_loop.py -k json`
- When --json is absent, the system shall print the human table. Check: `pytest tests/test_cli_loop.py -k human`
"""

_UNDERSPEC = """
## Goal
Make the loop better [NEEDS CLARIFICATION: what does "better" mean?]

## Exit Criteria
- It should work well.
"""


def test_well_formed_contract_passes():
    contract = parse_contract(_GOOD)
    result = validate_contract(contract)
    assert result.ok, result.problems
    assert len(contract.exit_criteria) == 2
    assert all(c.is_machine_checkable for c in contract.exit_criteria)


def test_clarification_marker_refused():
    result = validate_contract(parse_contract(_UNDERSPEC))
    assert not result.ok
    assert any("clarification marker" in p for p in result.problems)


def test_ambiguous_goal_refused():
    contract = parse_contract("## Goal\nTBD\n\n## Exit Criteria\n- When x, shall y. Check: `t`")
    result = validate_contract(contract)
    assert not result.ok
    assert any("ambiguous" in p for p in result.problems)


def test_criterion_missing_verifier_refused():
    contract = TaskContract(
        goal="Do the thing clearly.",
        exit_criteria=[
            ExitCriterion(
                text="When x happens the system shall do y",
                trigger="When x",
                outcome="shall do y",
                check=None,
            )
        ],
    )
    result = validate_contract(contract)
    assert not result.ok
    assert any("machine verifier" in p for p in result.problems)


def test_no_criteria_refused():
    contract = TaskContract(goal="A perfectly clear goal.", exit_criteria=[])
    result = validate_contract(contract)
    assert not result.ok
    assert any("no exit-criteria" in p for p in result.problems)


def test_parse_extracts_trigger_outcome_check():
    contract = parse_contract(_GOOD)
    c0 = contract.exit_criteria[0]
    assert c0.trigger and c0.trigger.lower().startswith("when")
    assert c0.outcome and "shall" in c0.outcome.lower()
    assert c0.check == "pytest tests/test_cli_loop.py -k json"


def test_parse_reads_gate_policy_and_verifier_kind():
    text = (
        "## Goal\nClear goal here.\n\n"
        "gate_policy: human-gated\nverifier_kind: deterministic\n\n"
        "## Exit Criteria\n- When x, the system shall y. Check: `pytest`\n"
    )
    contract = parse_contract(text)
    assert contract.gate_policy == "human-gated"
    assert contract.verifier_kind == "deterministic"


def test_each_exit_criterion_keeps_its_verifier_binding():
    knobs = contract_to_knobs(parse_contract(_GOOD))
    assert knobs["verifier_commands"] == [
        "pytest tests/test_cli_loop.py -k json",
        "pytest tests/test_cli_loop.py -k human",
    ]


def test_devflow_contract_without_wall_clock_is_refused():
    contract = parse_contract(
        "## Goal\nClear goal.\n\n## Stages\n- implement\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    result = validate_contract(contract)
    assert not result.ok
    assert "devflow contract missing wall_clock_s" in result.problems


def test_plain_contract_keeps_wall_clock_optional():
    contract = parse_contract(
        "## Goal\nClear goal.\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    assert validate_contract(contract).ok


def test_bounds_and_oracle_pin_list_are_parsed():
    contract = parse_contract(
        "## Goal\nClear goal.\n\n## Stages\n- implement\n\n"
        "## Bounds\nwall_clock_s: 3600\ncost_budget: 4.25\n"
        "oracle_pins:\n- tests/a.py\n- tests/b.py\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    assert contract.knobs["wall_clock_s"] == 3600.0
    assert contract.knobs["cost_budget"] == 4.25
    assert contract.knobs["oracle_pins"] == ["tests/a.py", "tests/b.py"]


def test_oracle_pin_missing_at_load_is_refused(tmp_path):
    contract = parse_contract(
        "## Goal\nClear goal.\n\noracle_pins: [missing.py]\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    result = validate_contract(contract, repo_root=tmp_path)
    assert not result.ok
    assert any(
        "missing.py" in problem and "does not exist" in problem for problem in result.problems
    )


def test_oracle_pin_escape_is_refused_naming_path(tmp_path):
    contract = parse_contract(
        "## Goal\nClear goal.\n\noracle_pins: [../outside.py]\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    result = validate_contract(contract, repo_root=tmp_path)
    assert not result.ok
    assert any("../outside.py" in problem and "escapes" in problem for problem in result.problems)


def test_oracle_pin_hash_is_captured_at_load(tmp_path):
    oracle = tmp_path / "oracle.py"
    oracle.write_bytes(b"baseline")
    contract = parse_contract(
        "## Goal\nClear goal.\n\noracle_pins: [oracle.py]\n\n"
        "## Exit Criteria\n- When x happens, the system shall do y. Check: `true`\n"
    )
    result = validate_contract(contract, repo_root=tmp_path)
    assert result.ok, result.problems
    assert contract.knobs["oracle_pins"]["oracle.py"]
