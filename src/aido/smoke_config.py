"""Smoke mode configuration for aido draft/research graphs.

Loaded from ~/.aido/smoke.yaml when present; falls back to fully-offline defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SmokeConfig:
    offline: bool = True
    use_real_gemini: bool = False
    use_real_db: bool = False
    model: str = "gemini-2.5-flash-lite"


def load_smoke_config() -> SmokeConfig:
    """Load smoke config from ~/.aido/smoke.yaml, falling back to defaults."""
    config_path = Path.home() / ".aido" / "smoke.yaml"
    if not config_path.exists():
        return SmokeConfig()
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(config_path.read_text()) or {}
        d = data.get("smoke", data)
        return SmokeConfig(
            offline=bool(d.get("offline", True)),
            use_real_gemini=bool(d.get("use_real_gemini", False)),
            use_real_db=bool(d.get("use_real_db", False)),
            model=str(d.get("model", "gemini-2.5-flash-lite")),
        )
    except Exception:  # noqa: BLE001 — smoke config load failure returns defaults
        return SmokeConfig()
