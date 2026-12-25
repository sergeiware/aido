"""Graph-level configuration for non-research graphs.

Provides YAML-driven config for review, implement, and fix graphs,
following the same pattern as ResearchConfig for the research graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import yaml

_DEFAULT_GEMINI_MODELS = ["gemini-3-flash-low", "gemini-3-flash-medium"]


@dataclass
class GraphConfig:
    """Configuration for review, implement, and fix graphs.

    Controls model choices, fallback chains, and timeouts.
    Loaded from YAML or constructed with defaults.
    """

    gemini_models: list[str] = field(default_factory=lambda: list(_DEFAULT_GEMINI_MODELS))
    gemini_timeout_s: int = 120
    claude_timeout_s: int = 120

    @classmethod
    def from_yaml(cls, path: str) -> GraphConfig:
        """Load config from a YAML file."""
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict | None) -> GraphConfig:
        """Create from a dict (e.g., deserialized state)."""
        if not data:
            return cls()
        return cls(
            gemini_models=data.get("gemini_models", list(_DEFAULT_GEMINI_MODELS)),
            gemini_timeout_s=data.get("gemini_timeout_s", 120),
            claude_timeout_s=data.get("claude_timeout_s", 120),
        )

    def to_dict(self) -> dict:
        """Serialize to dict for state storage."""
        return {
            "gemini_models": self.gemini_models,
            "gemini_timeout_s": self.gemini_timeout_s,
            "claude_timeout_s": self.claude_timeout_s,
        }
