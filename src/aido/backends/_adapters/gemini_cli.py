"""Gemini implementation of the private turn-adapter protocol."""

from __future__ import annotations

import json

from aido.auth import AuthRoute
from aido.backends import _run_cli_turn
from aido.backends.turn import (
    TurnResponse,
    deadline_expired,
    remaining_timeout_s,
    timeout_response,
)
from aido.dispatch import AuthorizedTurn
from aido.families import Family


def _parse_gemini_output(output: str) -> _run_cli_turn._ParsedCLIOutput:  # pragma: no mutate block
    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return _run_cli_turn._ParsedCLIOutput(output.strip())
    if not isinstance(data, dict):
        return _run_cli_turn._ParsedCLIOutput(output.strip(), parsed=data)
    usage = None
    models = data.get("stats", {}).get("models", {})
    if isinstance(models, dict):
        for model_stats in models.values():
            tokens = model_stats.get("tokens", {})
            if tokens:
                usage = {
                    "input_tokens": tokens.get("input", 0),
                    "output_tokens": tokens.get("candidates", 0),
                    "total_tokens": tokens.get("total", 0),
                }
                break
    return _run_cli_turn._ParsedCLIOutput(
        str(data.get("response", data.get("content", ""))), usage, parsed=data
    )


class _GeminiCLIBackend:
    """Run only a dispatcher-selected Gemini route; never rediscover a key."""

    def _invoke(self, turn: AuthorizedTurn) -> TurnResponse:
        from aido.cli_backends import _require_aido_project_root

        if turn._route not in {AuthRoute.SUBSCRIPTION_OAUTH, AuthRoute.SANCTIONED_PAID}:
            raise RuntimeError(
                f"Gemini route {turn._route.value!r} is absent from the authorized plan"
            )
        request = turn.request
        if deadline_expired(request):
            return timeout_response(request, Family.GEMINI, "gemini")
        if turn._route is AuthRoute.SANCTIONED_PAID:
            if turn._gemini_api_fallback is None:
                raise RuntimeError("authorized paid Gemini route has no dispatcher callback")
            return turn._gemini_api_fallback()
        command = ["gemini", "-p", request.prompt, "-o", "json", "--model", request.model]
        response = _run_cli_turn._run_cli_turn(
            command=command,
            request=request,
            family=Family.GEMINI,
            backend="gemini",
            timeout_s=remaining_timeout_s(request),
            cwd=_require_aido_project_root(),
            env=turn._child_env,
            parse_output=_parse_gemini_output,
        )
        if deadline_expired(request):
            return timeout_response(request, Family.GEMINI, "gemini", response)
        return response
