"""Factory functions for creating configured node helpers.

These factories reduce boilerplate by encapsulating the retry/fallback
patterns used across all graph domains.
"""

from __future__ import annotations

from collections.abc import Callable

from aido.cli_backends import CLIResponse
from aido.dispatch import AuthorizedInvoke
from aido.families import Family
from aido.node_calls import make_family_caller


def create_claude_caller(
    models: list[str],
    node_name: str,
    *,
    retries: int = 1,
    timeout_s: int = 120,
    timeout_backoff: float = 1.5,
    **default_kwargs,
) -> Callable[..., CLIResponse]:
    """Create a configured Claude caller with retry/fallback.

    Returns a callable that accepts (prompt, **override_kwargs) and
    handles the full retry + model fallback chain.

    Example:
        call_claude = create_claude_caller(
            ["opus", "sonnet"], "my_node", retries=2, timeout_s=300
        )
        response = call_claude("Analyze this code...")
    """
    from aido.nodes.common import _retry_claude_call

    def caller(prompt: str, **override_kwargs) -> CLIResponse:
        kwargs = {**default_kwargs, **override_kwargs}
        return _retry_claude_call(
            models,
            prompt,
            node_name=node_name,
            retries=retries,
            timeout_s=timeout_s,
            timeout_backoff=timeout_backoff,
            **kwargs,
        )

    return caller


def create_gemini_caller(
    models: list[str],
    node_name: str,
    *,
    timeout_s: int = 120,
    cli_retries: int = 1,
    invoke: AuthorizedInvoke | None = None,
    **default_kwargs,
) -> Callable[..., CLIResponse]:
    """Create a configured Gemini caller with fallback chain.

    Returns a callable that accepts (prompt, **override_kwargs) and
    handles the full model fallback chain.

    Example:
        call_gemini = create_gemini_caller(
            ["gemini-3-flash-low"], "search_node", timeout_s=90
        )
        response = call_gemini("Search for best practices...")
    """
    from aido.research_config import invoke_with_fallback

    def caller(prompt: str, **override_kwargs) -> CLIResponse:
        kwargs = {**default_kwargs, **override_kwargs}
        t = kwargs.pop("timeout_s", timeout_s)
        r = kwargs.pop("cli_retries", cli_retries)
        return invoke_with_fallback(
            models,
            make_family_caller(invoke, Family.GEMINI),
            prompt,
            timeout_s=t,
            node_name=node_name,
            cli_retries=r,
            **kwargs,
        )

    return caller
