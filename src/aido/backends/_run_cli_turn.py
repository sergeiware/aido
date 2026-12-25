"""Shared, synchronous CLI-turn execution with reap detection."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from aido.backends.turn import BackgroundReapError, TurnRequest, TurnResponse, TurnStopReason
from aido.families import Family


@dataclass(frozen=True)
class _ParsedCLIOutput:
    content: str
    usage: dict | None = None
    parsed: object | None = None
    truncated: bool = False


def _run_cli_turn(
    *,
    command: Sequence[str],
    request: TurnRequest,
    family: Family,
    backend: str,
    timeout_s: int,
    cwd: str,
    env: Mapping[str, str],
    parse_output: Callable[[str], _ParsedCLIOutput],
) -> TurnResponse:
    """Run and reap one attached child; a reap is raised, ordinary errors return."""
    try:
        result = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
            cwd=cwd,
            env=dict(env),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return TurnResponse(
            "",
            request.model,
            family,
            backend,
            False,
            error=f"{backend} timed out ({timeout_s}s)",
            stop_reason=TurnStopReason.TIMEOUT,
        )
    except FileNotFoundError:
        return TurnResponse(
            "",
            request.model,
            family,
            backend,
            False,
            error=f"{backend} executable not found: {command[0]}",
        )

    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    parsed = parse_output(result.stdout or "")
    reap_signature = (
        "exit 143"
        if result.returncode == 143
        else "Terminated: 15"
        if "Terminated: 15" in output
        else None
    )
    if reap_signature is not None and (not parsed.content.strip() or parsed.truncated):
        raise BackgroundReapError(f"CLI child was reaped ({reap_signature})")
    if result.returncode != 0:
        return TurnResponse(
            parsed.content,
            request.model,
            family,
            backend,
            False,
            error=(result.stderr or "").strip() or f"Exit code {result.returncode}",
            usage=parsed.usage,
            parsed=parsed.parsed,
        )
    if parsed.truncated and not parsed.content.strip():
        return TurnResponse(
            "",
            request.model,
            family,
            backend,
            False,
            error=f"{backend} stopped before returning content",
            usage=parsed.usage,
            parsed=parsed.parsed,
        )
    return TurnResponse(
        parsed.content,
        request.model,
        family,
        backend,
        True,
        usage=parsed.usage,
        parsed=parsed.parsed,
    )
