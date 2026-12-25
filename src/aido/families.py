"""Model-family resolution.

The registry is deliberately the sole authority for an alias.  Callers must not
fall back to a provider based on a substring or an implicit default.
"""

from __future__ import annotations

from enum import Enum


class Family(str, Enum):
    CLAUDE = "claude"
    GEMINI = "gemini"
    CODEX = "codex"


class UnknownModelFamilyError(ValueError):
    """Raised when no registered family claims a model alias."""


# Concrete aliases are intentionally listed here rather than inferred at call
# sites.  Prefix aliases cover the versioned model names emitted by providers.
MODEL_FAMILY_REGISTRY: dict[str, Family] = {
    "opus": Family.CLAUDE,
    "sonnet": Family.CLAUDE,
    "haiku": Family.CLAUDE,
    "pro": Family.GEMINI,
    "flash": Family.GEMINI,
    "flash-lite": Family.GEMINI,
    "deep-think": Family.GEMINI,
    "deep-research": Family.GEMINI,
    "codex:research": Family.CODEX,
    "codex:review": Family.CODEX,
    "codex:implement": Family.CODEX,
    "codex:fix": Family.CODEX,
    "codex:test": Family.CODEX,
}

_PREFIX_REGISTRY: tuple[tuple[str, Family], ...] = (
    ("claude-", Family.CLAUDE),
    ("gemini-", Family.GEMINI),
    ("codex:", Family.CODEX),
)


def resolve_family(alias: str) -> Family:
    """Return the registered family for *alias*, never guessing a default."""
    normalised = alias.strip().lower()
    # Existing depth configurations mark an authorized API transport as
    # ``api:<model>``. The marker is not part of the model alias.
    if normalised.startswith("api:"):
        normalised = normalised.removeprefix("api:")
    family = MODEL_FAMILY_REGISTRY.get(normalised)
    if family is not None:
        return family
    for prefix, family in _PREFIX_REGISTRY:
        if normalised.startswith(prefix):
            return family
    raise UnknownModelFamilyError(f"No model family is registered for alias {alias!r}")
