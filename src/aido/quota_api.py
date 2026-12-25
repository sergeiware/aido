"""Gemini quota, read from the Antigravity CLI's ``agy usage`` command.

Used for pre-flight checks, mid-run refresh, and the `aido quota` command.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

_USAGE_COMMAND_RE = re.compile(r"^[ \t]+usage[ \t]", re.MULTILINE)
_API_KEY_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")

# Model family constants
FAMILY_3X = "3x"
FAMILY_25 = "2.5"

# Regex for 3.x model detection (matches gemini-3-flash-*, gemini-3.1-pro-*, etc.)
_GEMINI_3X_RE = re.compile(r"^gemini-3[\.\d]*-(flash|pro)")


@dataclass
class QuotaBucket:
    """One quota window of the shared Gemini pool, such as ``gemini-weekly``."""

    model_id: str
    remaining_fraction: float  # 0.0–1.0
    reset_time: str  # ISO 8601


@dataclass
class QuotaSnapshot:
    """Point-in-time Gemini quota snapshot."""

    buckets: list[QuotaBucket] = field(default_factory=list)
    fetched_at: float = 0.0  # time.time()
    error: str | None = None


def get_model_family(model: str) -> str:
    """Map a Gemini model ID to its quota family.

    Returns FAMILY_3X for gemini-3-flash-*, gemini-3.1-pro-*, etc.
    Returns FAMILY_25 for gemini-2.5-flash, gemini-2.5-pro, etc.
    """
    # Strip api: prefix if present
    bare = model.removeprefix("api:")
    if _GEMINI_3X_RE.match(bare):
        return FAMILY_3X
    if bare.startswith("gemini-2.5"):
        return FAMILY_25
    # Default to 3x for unknown gemini models
    if bare.startswith("gemini-"):
        return FAMILY_3X
    return FAMILY_3X


def is_family_available(snapshot: QuotaSnapshot, family: str, threshold: float = 0.01) -> bool:
    """Check that every quota window of a family is above the threshold.

    A family with no windows in the snapshot is not available.
    """
    fractions = [
        bucket.remaining_fraction
        for bucket in snapshot.buckets
        if get_model_family(bucket.model_id) == family
    ]
    return bool(fractions) and min(fractions) > threshold


def _find_agy() -> str | None:
    return shutil.which("agy")


def _run_agy(agy: str, args: list[str], cwd: str, timeout_s: int) -> subprocess.CompletedProcess:
    env = {name: value for name, value in os.environ.items() if name not in _API_KEY_VARS}
    return subprocess.run(
        [agy, *args],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def _parse_buckets(payload: dict) -> list[QuotaBucket]:
    buckets = []
    for group in payload["command"]["data"]["groups"]:
        for window in group["buckets"]:
            bucket_id = window.get("id", "")
            fraction = window.get("remaining_fraction")
            if bucket_id.startswith("gemini-") and fraction is not None:
                buckets.append(
                    QuotaBucket(
                        model_id=bucket_id,
                        remaining_fraction=float(fraction),
                        reset_time=window.get("reset_time", ""),
                    )
                )
    return buckets


def _failed(error: str) -> QuotaSnapshot:
    return QuotaSnapshot(error=error, fetched_at=time.time())


def fetch_quota(timeout_s: int = 10) -> QuotaSnapshot:
    """Read Gemini quota from ``agy usage --json``.

    Never raises — returns QuotaSnapshot with error field set on failure.
    """
    agy = _find_agy()
    if not agy:
        return _failed("Gemini quota unavailable: the agy CLI is not on PATH")

    try:
        with tempfile.TemporaryDirectory() as cwd:
            # An agy without the usage command would read "usage" as a model prompt.
            listed = _run_agy(agy, ["--help"], cwd, timeout_s)
            if listed.returncode or not _USAGE_COMMAND_RE.search(listed.stdout + listed.stderr):
                return _failed("Gemini quota unavailable: this agy has no usage command")
            done = _run_agy(agy, ["usage", "--json"], cwd, timeout_s)
        if done.returncode:
            return _failed(f"Gemini quota unavailable: agy usage exited {done.returncode}")
        buckets = _parse_buckets(json.loads(done.stdout))
    except subprocess.TimeoutExpired:
        return _failed("Gemini quota unavailable: agy usage timed out")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return _failed("Gemini quota unavailable: agy usage output was not readable")

    if not buckets:
        return _failed("Gemini quota unavailable: agy usage reported no Gemini quota")
    return QuotaSnapshot(buckets=buckets, fetched_at=time.time())
