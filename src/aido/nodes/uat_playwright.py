"""Optional Playwright-CLI accessibility-tree UAT verifier.

The node intentionally uses Playwright CLI's text snapshot workflow rather than
a screenshot or vision model.  Playwright CLI is an operator-installed optional
tool; a missing binary, unreachable target, or empty snapshot is a failed UAT.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

CommandRunner = Callable[[list[str]], tuple[int, str, str]]


@dataclass
class UATResult:
    """Result of one accessibility-tree UAT attempt."""

    verdict: str
    ui_verified: bool
    reason: str
    snapshot: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


def _subprocess_runner(command: list[str]) -> tuple[int, str, str]:
    """Run one Playwright CLI command without a shell."""
    proc = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def capture_accessibility_snapshot(
    target_url: str,
    *,
    command_runner: CommandRunner | None = None,
    cli_command: str = "playwright-cli",
) -> UATResult:
    """Open ``target_url`` and capture its Playwright CLI accessibility snapshot.

    ``playwright-cli open`` establishes the target page for the CLI session;
    ``playwright-cli snapshot`` emits its accessibility tree.  Any command error
    fails closed, so a missing optional installation can never verify a UI.
    """
    runner = command_runner or _subprocess_runner
    open_command = [cli_command, "open", target_url]
    snapshot_command = [cli_command, "snapshot"]
    try:
        open_code, open_stdout, open_stderr = runner(open_command)
        if open_code != 0:
            return UATResult(
                verdict="fail",
                ui_verified=False,
                reason="Playwright CLI could not open the UAT target",
                evidence={
                    "command": open_command,
                    "exit_code": open_code,
                    "stdout_tail": open_stdout[-1000:],
                    "stderr_tail": open_stderr[-1000:],
                },
            )
        snapshot_code, snapshot_stdout, snapshot_stderr = runner(snapshot_command)
    except FileNotFoundError:
        return UATResult(
            verdict="fail",
            ui_verified=False,
            reason="Playwright CLI is not installed",
            evidence={"command": open_command, "error": "command not found"},
        )
    except subprocess.TimeoutExpired:
        return UATResult(
            verdict="fail",
            ui_verified=False,
            reason="Playwright CLI accessibility snapshot timed out",
            evidence={"command": snapshot_command, "error": "timeout"},
        )

    snapshot = snapshot_stdout.strip()
    if snapshot_code != 0 or not snapshot:
        return UATResult(
            verdict="fail",
            ui_verified=False,
            reason="Playwright CLI could not capture an accessibility snapshot",
            evidence={
                "command": snapshot_command,
                "exit_code": snapshot_code,
                "stdout_tail": snapshot_stdout[-1000:],
                "stderr_tail": snapshot_stderr[-1000:],
            },
        )
    return UATResult(
        verdict="pass",
        ui_verified=True,
        reason="Playwright CLI accessibility snapshot captured",
        snapshot=snapshot,
        evidence={"command": snapshot_command, "exit_code": snapshot_code},
    )


def make_uat_playwright_node(
    definition: Any,
    *,
    trace: Any | None = None,
    command_runner: CommandRunner | None = None,
    cli_command: str = "playwright-cli",
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build the optional UAT node selected by ``uat_verifier: playwright_cli``.

    Contracts opt in with both ``uat_verifier`` and ``uat_target_url``.  A failed
    capture is recorded as a verifier failure and returns ``ui_verified=False``.
    """
    if definition.uat_verifier != "playwright_cli":
        raise ValueError("make_uat_playwright_node requires uat_verifier='playwright_cli'")
    target_url = definition.uat_target_url

    def _uat(state: dict[str, Any]) -> dict[str, Any]:
        result = capture_accessibility_snapshot(
            target_url, command_runner=command_runner, cli_command=cli_command
        )
        run_id = state.get("run_id")
        if trace is not None and run_id:
            trace.append(
                run_id,
                "verifier",
                "uat-playwright",
                attributes={
                    "verdict": result.verdict,
                    "ui_verified": result.ui_verified,
                    "uat_verifier": "playwright_cli",
                    **result.evidence,
                },
            )
        return {"uat": asdict(result)}

    return _uat
