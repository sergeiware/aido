"""Resolve a configured machine identity for billing and telemetry."""

from __future__ import annotations

import os
from pathlib import Path

MachineIdSource = str  # "env" | "marker" | "unset"


def resolve_machine_id() -> tuple[str, MachineIdSource]:
    """Return the environment or configured marker identity, and its source.

    An unset identity stays unknown so an ephemeral hostname cannot determine
    billing classification or label telemetry.
    """
    env = os.environ.get("AIDO_MACHINE_ID", "").strip()
    if env:
        return env, "env"

    # Services can point to an operator-managed marker when their identity is
    # provisioned in a file. The path is explicit so standalone installations
    # never pick up a marker from another application's host configuration.
    marker_path = os.environ.get("AIDO_MACHINE_ID_FILE", "").strip()
    if not marker_path:
        return "", "unset"

    try:
        marker = Path(marker_path).expanduser().read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return "", "unset"

    return (marker, "marker") if marker else ("", "unset")


def machine_id() -> str:
    """The configured machine name, or ``""`` when the host is unprovisioned."""
    return resolve_machine_id()[0]


def machine_label() -> str:
    """The machine name for telemetry, or ``"unknown"`` when unprovisioned.

    An explicit ``"unknown"`` keeps an unprovisioned host visible in
    aggregation instead of spraying one row per ephemeral hostname.
    """
    return machine_id() or "unknown"
