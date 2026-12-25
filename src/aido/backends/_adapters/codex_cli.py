"""Codex implementation of the private turn-adapter protocol."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from aido.backends import _run_cli_turn
from aido.backends.turn import (
    TurnRequest,
    TurnResponse,
    TurnStopReason,
    deadline_expired,
    remaining_timeout_s,
    timeout_response,
)
from aido.dispatch import AuthorizedTurn
from aido.families import Family
from aido.tool_paths import cx_path


def _codex_profile_path(role: str) -> Path:
    return Path.home() / ".codex" / f"{role}.config.toml"


def _parse_codex_output(output: str) -> _run_cli_turn._ParsedCLIOutput:
    content = output.strip()
    if "Terminated: 15" in content:
        return _run_cli_turn._ParsedCLIOutput("")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return _run_cli_turn._ParsedCLIOutput(content)
    return _run_cli_turn._ParsedCLIOutput(content, parsed=parsed)


class _CodexCLIBackend:
    """Run the configured Codex CLI wrapper under dispatcher-owned authorization."""

    @property
    def capabilities(self):
        from aido.research.backends import ModelCapabilities

        return ModelCapabilities.for_family(Family.CODEX)

    def _run(
        self,
        command: list[str],
        request: TurnRequest,
        turn: AuthorizedTurn,
        *,
        backend: str,
    ) -> TurnResponse:
        from aido.cli_backends import _claude_subprocess_sem, _require_aido_project_root

        child_environment = dict(turn._child_env)
        child_environment.pop("OPENAI_API_KEY", None)
        if deadline_expired(request):
            return timeout_response(request, Family.CODEX, backend)
        with _claude_subprocess_sem:
            response = _run_cli_turn._run_cli_turn(
                command=command,
                request=request,
                family=Family.CODEX,
                backend=backend,
                timeout_s=remaining_timeout_s(request),
                cwd=_require_aido_project_root(),
                env=child_environment,
                parse_output=_parse_codex_output,
            )
        if deadline_expired(request):
            return timeout_response(request, Family.CODEX, backend, response)
        return response

    def _probe_output_schema(self, request: TurnRequest, turn: AuthorizedTurn) -> TurnResponse:
        return self._run([str(cx_path()), "--help"], request, turn, backend="cx capability probe")

    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        from aido.model_registry import TRANSPORT_CAPABILITIES

        request = turn.request
        if request.model not in TRANSPORT_CAPABILITIES:
            raise ValueError(f"Unregistered Codex role {request.model!r}")
        role = request.model.removeprefix("codex:")
        profile = _codex_profile_path(role)
        if not profile.is_file():
            raise RuntimeError(
                f"Required Codex role profile {profile} is missing. "
                "Create or install the role profile before running the codex backend."
            )
        if request.output_schema is not None and not self.capabilities.supports_structured_output:
            raise RuntimeError(
                f"Codex model {request.model!r} does not support "
                "capabilities.supports_structured_output"
            )

        command = [str(cx_path()), role]
        if request.effort:
            command.extend(["--effort", request.effort])
        prompt = "\n\n".join(part for part in (request.system_prompt, request.prompt) if part)
        if request.output_schema is None:
            return self._run(command + [prompt], request, turn, backend=request.model)
        probe = self._probe_output_schema(request, turn)
        if probe.stop_reason == TurnStopReason.TIMEOUT:
            return probe
        if "--output-schema" not in f"{probe.content}\n{probe.error or ''}":
            raise RuntimeError(
                "Configured Codex CLI wrapper lacks --output-schema passthrough; "
                "upgrade the wrapper before using structured output."
            )
        with NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8") as schema_file:
            json.dump(request.output_schema, schema_file)
            schema_file.flush()
            return self._run(
                command + ["--output-schema", schema_file.name, prompt],
                request,
                turn,
                backend=request.model,
            )
