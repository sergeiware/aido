"""Tests for the optional Playwright-CLI accessibility-tree UAT verifier."""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from aido.loop_config import LoopDefinition, resolve_loop_definition
from aido.loop_contract import contract_to_knobs, parse_contract
from aido.nodes.uat_playwright import make_uat_playwright_node
from aido.run_trace import RunTrace, ensure_schema, new_run_id


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return RunTrace(engine)


def test_uat_captures_accessibility_tree_without_a_screenshot():
    commands: list[list[str]] = []

    def runner(command: list[str]) -> tuple[int, str, str]:
        commands.append(command)
        if command[1] == "open":
            return 0, "opened", ""
        return 0, '- button "Save"\n- textbox "Email"', ""

    definition = LoopDefinition(
        task="verify local UI",
        uat_verifier="playwright_cli",
        uat_target_url="http://127.0.0.1:8000/",
    )
    result = make_uat_playwright_node(definition, command_runner=runner)({})["uat"]

    assert result["ui_verified"] is True
    assert result["snapshot"] == '- button "Save"\n- textbox "Email"'
    assert commands == [
        ["playwright-cli", "open", "http://127.0.0.1:8000/"],
        ["playwright-cli", "snapshot"],
    ]
    assert all("screenshot" not in command for command in commands)


def test_contract_fields_opt_into_playwright_uat():
    contract = parse_contract(
        "## Goal\n"
        "Verify the local UI.\n\n"
        "## Exit Criteria\n"
        "- When UAT runs, the system shall capture an accessibility tree. "
        "Check: `playwright-cli snapshot`\n\n"
        "## Budgets & Policy\n"
        "- uat_verifier: playwright_cli\n"
        "- uat_target_url: http://127.0.0.1:8000/\n"
    )

    definition = resolve_loop_definition(contract.goal, contract=contract_to_knobs(contract))

    assert definition.uat_verifier == "playwright_cli"
    assert definition.uat_target_url == "http://127.0.0.1:8000/"


def test_uat_snapshot_failure_is_recorded_and_fails_closed():
    trace = _trace()
    run_id = trace.start_run(new_run_id(), "loop.contract")
    definition = LoopDefinition(
        task="verify local UI",
        uat_verifier="playwright_cli",
        uat_target_url="http://127.0.0.1:8000/",
    )

    def missing_cli(command: list[str]) -> tuple[int, str, str]:
        raise FileNotFoundError(command[0])

    result = make_uat_playwright_node(definition, trace=trace, command_runner=missing_cli)(
        {"run_id": run_id}
    )["uat"]

    assert result["ui_verified"] is False
    assert result["verdict"] == "fail"
    assert "not installed" in result["reason"]
    event = trace.get_events(run_id)[0]
    assert event.obs_type == "verifier"
    assert event.attributes["verdict"] == "fail"
    assert event.attributes["ui_verified"] is False
