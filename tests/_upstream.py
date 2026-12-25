"""Locate the configured upstream checkout for byte-bound vendor tests.

Each test needs the historical commit pinned by its vendor record.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from aido.aido_config import load_ai_harness_source

_WORKSPACE = Path(__file__).resolve().parents[1]


def upstream_ai_harness() -> Path | None:
    """The canonical working tree, if the checkout exists."""
    candidate = load_ai_harness_source(_WORKSPACE).repository
    return candidate if (candidate / ".git").exists() else None


def has_upstream_commit(repository: Path, oid: str) -> bool:
    """Whether *oid* is a commit present in *repository* (never fetches).

    Splits "this clone predates/lacks the pinned commit" (an environment fact these
    tests must skip on) from "the commit is here but the recorded path or bytes are
    wrong" (a real record defect the caller must fail on). Collapsing the two would
    turn every genuine staleness into a silent skip.
    """
    probe = subprocess.run(
        ["git", "-C", str(repository), "cat-file", "-e", f"{oid}^{{commit}}"],
        check=False,
        capture_output=True,
    )
    return probe.returncode == 0
