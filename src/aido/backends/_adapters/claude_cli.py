"""Claude Code implementation of the private turn-adapter protocol."""

from __future__ import annotations

import json
import time
from typing import Any

from aido.backends import _run_cli_turn
from aido.backends.turn import (
    TurnResponse,
    deadline_expired,
    remaining_timeout_s,
    timeout_response,
)
from aido.dispatch import AuthorizedTurn
from aido.families import Family


def _parse_claude_output(output: str, *, stream: bool) -> _run_cli_turn._ParsedCLIOutput:
    usage: dict[str, Any] | None = None
    parsed: object | None = None
    truncated = False
    if stream:
        blocks: list[str] = []
        result_subtype: str | None = None
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "assistant":
                blocks.extend(
                    block["text"].strip()
                    for block in event.get("message", {}).get("content", [])
                    if block.get("type") == "text" and block.get("text", "").strip()
                )
            elif event.get("type") == "result":
                usage = event.get("usage")
                result_subtype = event.get("subtype")
                truncated = event.get("subtype") == "error_max_turns"
        return _run_cli_turn._ParsedCLIOutput(
            max(blocks, key=len) if blocks else "",
            usage,
            parsed={"subtype": result_subtype} if result_subtype else None,
            truncated=truncated,
        )
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return _run_cli_turn._ParsedCLIOutput(output.strip())
    if not isinstance(parsed, dict):
        return _run_cli_turn._ParsedCLIOutput(output.strip(), parsed=parsed)
    return _run_cli_turn._ParsedCLIOutput(
        str(parsed.get("result", "")),
        parsed.get("usage"),
        parsed=parsed,
        truncated=parsed.get("subtype") == "error_max_turns",
    )


class _ClaudeCLIBackend:
    """Run Claude Code under the dispatcher's request-bound authorization."""

    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        from aido.cli_backends import (
            CLIResponse,
            _claude_subprocess_sem,
            _log_call,
            _record_to_active_tracker,
            _require_aido_project_root,
        )

        request = turn.request
        if deadline_expired(request):
            return timeout_response(request, Family.CLAUDE, "claude-code")
        stream = request.max_turns > 1
        command = [
            "claude",
            "-p",
            request.prompt,
            "--output-format",
            "stream-json" if stream else "json",
            "--max-turns",
            str(request.max_turns),
            "--model",
            request.model,
        ]
        if request.effort:
            command.extend(["--effort", request.effort])
        if request.system_prompt:
            command.extend(["--append-system-prompt", request.system_prompt])
        if request.allowed_tools:
            command.extend(["--allowed-tools", ",".join(request.allowed_tools)])
        if request.max_budget_usd is not None:
            command.extend(["--max-budget-usd", str(request.max_budget_usd)])
        if request.output_schema is not None:
            command.extend(["--json-schema", json.dumps(request.output_schema)])

        started = time.time()
        with _claude_subprocess_sem:
            response = _run_cli_turn._run_cli_turn(
                command=command,
                request=request,
                family=Family.CLAUDE,
                backend="claude-code",
                timeout_s=remaining_timeout_s(request),
                cwd=_require_aido_project_root(),
                env=turn._child_env,
                parse_output=lambda output: _parse_claude_output(output, stream=stream),
            )
        if deadline_expired(request):
            return timeout_response(request, Family.CLAUDE, "claude-code", response)
        legacy = CLIResponse(
            response.content,
            response.model,
            response.backend,
            response.success,
            response.error,
            response.usage,
        )
        if isinstance(response.parsed, dict):
            try:
                from aido.tracking.model_currency import record_from_response

                record_from_response(response.parsed.get("modelUsage"))
            except Exception:  # noqa: BLE001, S110 — telemetry must never break a turn
                pass
        _record_to_active_tracker(legacy, f"claude:{request.model}")
        _log_call("claude", request.model, started, legacy)
        return response
