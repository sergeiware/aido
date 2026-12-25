"""OpenAI Responses transport for the configured Azure OpenAI gateway.

Kept out of ``research.backends`` on purpose: that module is the Claude *Messages*
port ("Messages-port strategy interface for Claude model calls"), and this speaks a
different wire protocol — OpenAI's ``/responses`` shape, with ``input``/``output``
instead of ``messages``/``content``.  Bolting a second protocol onto
``MessagesBackend`` would force every Claude-shaped caller to branch on which
protocol it got.

Deliberately uses ``httpx`` rather than the ``openai`` SDK.  The SDK reads
``OPENAI_API_KEY`` from the environment automatically, which is precisely the
credential :func:`aido.auth._detect_family_hazards` refuses — installing it would
put an implicit metered-spend path one stray export away.  ``httpx`` is already a
direct dependency and the request is a single JSON POST, so the SDK buys nothing
here.

Authentication is the gateway's ``api-key`` header, NOT ``Authorization: Bearer``
(verified live 2026-08-04).  Never use a models-list call as a health check:
``GET /openai/v1/models`` returns 403 "list operation is disabled for enterprise
data security" even with a valid key.  Use ``GET /info/models`` (unauthenticated)
for the catalog and a real ``POST /responses`` to check credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from aido.auth import AuthGrant

log = structlog.get_logger("aido.research.openai_backend")

# Path appended to the gateway base URL. The gateway mounts the OpenAI-compatible
# surface under /openai/v1.
RESPONSES_PATH = "/openai/v1/responses"

_DEFAULT_TIMEOUT_SECONDS = 120.0


class OpenAIGatewayError(RuntimeError):
    """A gateway call failed. The message carries status and body, never the key."""


@dataclass(frozen=True)
class OpenAIResponse:
    """Normalized result of one gateway call.

    ``text`` is the concatenated assistant output. ``usage`` is the raw usage dict
    when the gateway returned one, so a caller can record token counts without this
    module inventing a schema.
    """

    text: str
    model: str
    usage: dict | None = None


def _extract_text(payload: dict) -> str:
    """Pull assistant text out of a Responses-API payload.

    Prefers ``output_text`` when the gateway supplies it, else walks
    ``output[].content[]`` collecting ``output_text`` parts. Tolerates both because
    the convenience field is not guaranteed on every deployment, and a silently
    empty string would look identical to a refusal.
    """
    direct = payload.get("output_text")
    if isinstance(direct, str) and direct:
        return direct
    parts: list[str] = []
    for item in payload.get("output") or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "output_text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts)


class AzureOpenAIGatewayBackend:
    """Single-turn OpenAI transport bound to a resolver-produced gateway grant.

    Construction is guarded on the grant's family AND route, mirroring
    ``_APIBackend``/``_VertexBackend``: only a ``Family.CODEX`` grant carrying
    :data:`AuthRoute.GATEWAY_API` may build one, so no other family's credential
    handle can reach this transport.
    """

    def __init__(self, grant: AuthGrant, *, base_url: str | None = None) -> None:
        from aido.auth import AuthGrant as _AuthGrant
        from aido.auth import AuthRoute
        from aido.families import Family
        from aido.provider_config import azure_gateway_base_url

        if not isinstance(grant, _AuthGrant):
            raise TypeError("AzureOpenAIGatewayBackend requires a resolver-produced AuthGrant")
        if grant.target.family is not Family.CODEX or grant.route is not AuthRoute.GATEWAY_API:
            raise TypeError("AzureOpenAIGatewayBackend requires a Codex GATEWAY_API AuthGrant")

        key = grant._consume(grant.route)._secret
        if not key:
            raise ValueError("The resolved gateway grant has no Azure credential material.")
        resolved_url = base_url or azure_gateway_base_url()
        if not resolved_url:
            raise ValueError(
                "No gateway base URL: set AZURE_OPENAI_BASE_URL or pass base_url explicitly."
            )
        self._key = key
        self._base_url = resolved_url.rstrip("/")

    @property
    def base_url(self) -> str:
        """The gateway root this backend posts to (no credential material)."""
        return self._base_url

    def create(
        self,
        *,
        model: str,
        input: str,
        max_output_tokens: int | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        **extra: Any,
    ) -> OpenAIResponse:
        """Send one Responses-API call and return the normalized result.

        *model* is translated to this endpoint's deployment name at the boundary
        (``azure_openai_model_name``), the same chokepoint discipline
        ``_APIBackend._deployment_model`` applies for Foundry.  Raises
        :class:`OpenAIGatewayError` on any non-2xx status, with the body included
        so a 403/429 is diagnosable — the key is never part of that message.
        """
        import httpx

        from aido.model_registry import azure_openai_model_name

        deployment = azure_openai_model_name(model)
        if deployment != model:
            log.info("azure_openai_model_translated", requested=model, deployment=deployment)

        body: dict[str, Any] = {"model": deployment, "input": input}
        if max_output_tokens is not None:
            body["max_output_tokens"] = max_output_tokens
        body.update(extra)

        url = f"{self._base_url}{RESPONSES_PATH}"
        try:
            response = httpx.post(
                url,
                json=body,
                headers={"api-key": self._key, "Content-Type": "application/json"},
                timeout=timeout,
            )
        except httpx.HTTPError as exc:
            raise OpenAIGatewayError(f"Gateway request to {url} failed: {exc}") from exc

        if response.status_code >= 400:
            raise OpenAIGatewayError(
                f"Gateway returned HTTP {response.status_code} for model={deployment}: "
                f"{response.text[:500]}"
            )

        payload = response.json()
        text = _extract_text(payload)
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else None
        log.info(
            "azure_openai_call_complete",
            model=deployment,
            status=response.status_code,
            chars=len(text),
        )
        return OpenAIResponse(text=text, model=payload.get("model") or deployment, usage=usage)


def make_azure_openai_backend(model: str) -> AzureOpenAIGatewayBackend:
    """Resolve authorization for *model* and construct the gateway transport.

    The composition root for this axis: it routes *model* through
    :func:`select_openai_backend` (so an unregistered GPT id fails loudly rather
    than reaching the network) and mints a request-bound grant with
    ``endpoint="responses"``, which is what selects ``GATEWAY_API`` in
    ``auth._routes_for``.
    """
    from aido.auth import resolve_auth
    from aido.families import Family
    from aido.model_registry import select_openai_backend
    from aido.provider_config import is_azure_gateway_backend

    backend_name = select_openai_backend(model)
    if not is_azure_gateway_backend(backend_name):
        raise OpenAIGatewayError(
            f"Model '{model}' routes to backend '{backend_name}', which has no transport."
        )
    grant = resolve_auth(Family.CODEX, model=model, endpoint="responses")
    return AzureOpenAIGatewayBackend(grant)
