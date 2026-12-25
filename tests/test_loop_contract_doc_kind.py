"""Tests for the loop-contract doc-kind registration (TASK-0 T-2.1).

The kind loads through the shared doc-contract registry, and the authored
template's example criteria parse into machine-checkable form.
"""

from __future__ import annotations

from pathlib import Path

from aido.doc_contract.region_registry import known_kinds, load_registry
from aido.loop_contract import parse_contract


def test_loop_contract_kind_registered():
    assert "loop-contract" in known_kinds()
    registry = load_registry("loop-contract", "1.0.0")
    assert registry.doc_kind == "loop-contract"
    assert "exit_criteria" in registry.regions
    assert "approval_log" in registry.regions


def test_template_exists_with_regions():
    tmpl = (
        Path(__file__).resolve().parents[1] / "src/aido/templates/tools/loop-contract-TEMPLATE.md"
    )
    text = tmpl.read_text()
    assert 'template_version: "loop-contract-1.0.0"' in text
    for region in ("goal", "scope", "exit_criteria", "budgets_and_policy", "approval_log"):
        assert f'doc:region name="{region}"' in text


def test_template_criteria_shape_parses():
    # A filled-in version of the template's criterion shape must be machine-checkable.
    filled = (
        "## Goal\nShip a working widget.\n\n"
        "## Exit Criteria\n"
        "- When the build runs, the system shall pass all tests. Check: `pytest`\n"
    )
    contract = parse_contract(filled)
    assert contract.exit_criteria[0].is_machine_checkable
