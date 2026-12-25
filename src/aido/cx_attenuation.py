"""Closed parsing and live acquisition of ``cx`` credential-attenuation evidence."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_PREFIX = "cx-aido-attestation:"
_FIELDS = {"adapter", "policy_version", "result", "route"}
_POLICY_VERSION = "cx-aido-attenuation/1"


class CxAttenuationError(RuntimeError):
    """Live ``cx`` evidence was absent, malformed, refused, or unsupported."""


@dataclass(frozen=True, init=False)
class CxAttenuationAttestation:
    """An immutable passing tuple created only by the closed parser."""

    adapter: Literal["bwrap"]
    policy_version: Literal["cx-aido-attenuation/1"]
    result: Literal["pass"]
    route: Literal["oauth", "azure"]

    @classmethod
    def _from_validated(cls, value: dict[str, str]) -> CxAttenuationAttestation:
        evidence = object.__new__(cls)
        for field in ("adapter", "policy_version", "result", "route"):
            object.__setattr__(evidence, field, value[field])
        return evidence

    def as_dict(self) -> dict[str, str]:
        """Return the canonical manifest payload for this validated tuple."""
        return {
            "adapter": self.adapter,
            "policy_version": self.policy_version,
            "result": self.result,
            "route": self.route,
        }

    def canonical_json(self) -> str:
        """Return the normalized bytes-equivalent representation used for comparison."""
        return json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))


def _closed_object(raw: str) -> dict[str, Any]:
    duplicate = False

    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                duplicate = True
            result[key] = value
        return result

    try:
        value = json.loads(raw, object_pairs_hook=pairs)
    except (TypeError, json.JSONDecodeError) as exc:
        raise CxAttenuationError("cx credential-attenuation evidence is malformed") from exc
    if duplicate or not isinstance(value, dict) or set(value) != _FIELDS:
        raise CxAttenuationError("cx credential-attenuation evidence is malformed")
    return value


def attestation_from_payload(value: object) -> CxAttenuationAttestation:
    """Validate one decoded manifest payload against the supported passing tuple matrix."""
    if not isinstance(value, dict) or set(value) != _FIELDS:
        raise CxAttenuationError("cx credential-attenuation evidence is malformed")
    if any(not isinstance(item, str) for item in value.values()):
        raise CxAttenuationError("cx credential-attenuation evidence is malformed")
    if (
        value["policy_version"] != _POLICY_VERSION
        or value["adapter"] != "bwrap"
        or value["route"] not in {"oauth", "azure"}
        or value["result"] != "pass"
    ):
        raise CxAttenuationError("cx credential-attenuation evidence is unsupported or refused")
    return CxAttenuationAttestation._from_validated(value)


def parse_cx_attenuation_attestation(stderr: str, *, returncode: int) -> CxAttenuationAttestation:
    """Parse exactly one prefixed passing attestation from a successful ``cx`` call."""
    if isinstance(returncode, bool) or not isinstance(returncode, int) or returncode != 0:
        raise CxAttenuationError("cx credential-attenuation verification failed")
    if not isinstance(stderr, str):
        raise CxAttenuationError("cx credential-attenuation evidence is malformed")
    lines = [line.removeprefix(_PREFIX) for line in stderr.splitlines() if line.startswith(_PREFIX)]
    if len(lines) != 1:
        raise CxAttenuationError("cx credential-attenuation evidence is absent or duplicated")
    return attestation_from_payload(_closed_object(lines[0]))


def get_cx_attenuation_evidence(
    worktree: str | Path,
    *,
    cx_command: str = "cx",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> CxAttenuationAttestation:
    """Run the narrow live verifier and return only validated, redacted evidence."""
    root = Path(worktree).resolve()
    argv = [cx_command, "--aido-attenuated", "verify", "-C", str(root)]
    try:
        result = runner(argv, cwd=root, capture_output=True, check=False, text=True)
    except OSError as exc:
        raise CxAttenuationError("cx credential-attenuation verifier could not execute") from exc
    return parse_cx_attenuation_attestation(result.stderr, returncode=result.returncode)
