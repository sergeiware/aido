"""Protocol contracts for AIDO extensibility.

These protocols define the extension surface for custom backends,
node factories, and search providers. AIDO packages implement these
protocols to plug into the aido orchestrator.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class CLIResponseLike(Protocol):
    """Protocol for CLI backend responses."""

    content: str
    model: str
    backend: str
    success: bool
    error: str | None


@runtime_checkable
class SearchBackend(Protocol):
    """Protocol for web search backends (Gemini, custom).

    Implementations search the web and return findings.
    """

    def search(self, queries: list[str], *, timeout_s: int = 120, **kwargs) -> CLIResponseLike: ...


@runtime_checkable
class NodeFunc(Protocol):
    """Protocol for LangGraph node functions.

    All node functions take a state dict and return state updates.
    """

    def __call__(self, state: dict) -> dict: ...
