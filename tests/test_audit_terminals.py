from __future__ import annotations

import pytest

from aido.audit_round_node import select_terminal
from aido.devflow_terminals import TerminalOutcome, derive_terminal_lifecycle


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (TerminalOutcome.SUCCEEDED, "completed"),
        (TerminalOutcome.CONVERGED, "completed"),
        (TerminalOutcome.FAILED_VERIFIER, "failed"),
        (TerminalOutcome.HALTED_INFRASTRUCTURE, "halted"),
        (TerminalOutcome.NEEDS_HUMAN_DECISION, "halted"),
    ],
)
def test_terminal_lifecycle_parity(outcome, status):
    assert derive_terminal_lifecycle({"payload": {"terminal_outcome": outcome.value}}) == (
        status,
        outcome,
    )


def test_terminal_precedence_is_single_and_fixed():
    assert (
        select_terminal({"converged": True, "fingerprint": True, "scope": True})
        is TerminalOutcome.HALTED_SCOPE
    )
    assert select_terminal({"cancelled": True, "scope": True}) is TerminalOutcome.CANCELLED
