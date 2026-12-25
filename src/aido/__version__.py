"""Version string for aido (SemVer). Bump on every change.

Single source of truth — referenced by pyproject.toml, CLI --version,
run log headers, and report provenance sections.

Versioning rules:
  MAJOR — breaking changes to CLI interface, config format, or graph API
  MINOR — new features, new graphs, new config fields (backwards-compatible)
  PATCH — bug fixes, refactors, doc updates, test additions
"""

import subprocess
from pathlib import Path

__version__ = "0.7.0"


def version_info() -> str:
    """Return version string with git SHA for traceability.

    Example: 'aido 0.5.0 (g1a2b3c4)' or 'aido 0.5.0' if git unavailable.
    """
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"aido {__version__} (g{sha})"
    except Exception:  # noqa: BLE001 — git SHA fetch failure falls back to version-only string
        return f"aido {__version__}"
