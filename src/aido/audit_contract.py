"""Fail-closed parser and pre-dispatch checks for ``## Audit`` contracts."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from aido.cx_attenuation import CxAttenuationAttestation
from aido.loop_contract import TaskContract, parse_contract, validate_contract

_SECTION = re.compile(
    r"^##\s+Audit\s*$\n(?P<body>.*?)(?=^##\s+|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)


class AuditContractError(ValueError):
    pass


@dataclass(frozen=True)
class AuditContract:
    task: TaskContract
    target: str
    kind: str
    allowed_paths: tuple[str, ...]
    forbidden_surfaces: tuple[str, ...]
    required_checks: tuple[str, ...]
    executor: dict[str, str]
    auditor: dict[str, str]
    max_rounds: int = 10
    stagnation_rounds: int = 2
    fingerprint_recurrence_halt: int = 2
    max_files_changed: int = 0
    max_changed_lines: int = 0
    max_total_diff_bytes: int = 0
    max_tokens_per_turn: int = 0
    sandbox: str = "workspace-write"
    network: str = "disabled"
    credentials: str = "absent"
    authority: str = "local-checkpoint-only"


def parse_audit_section(text: str, *, repo_root: str | Path) -> AuditContract:
    match = _SECTION.search(text)
    if not match:
        raise AuditContractError("missing ## Audit section")
    body = match.group("body").strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        raw = yaml.safe_load(body) or {}
    except yaml.YAMLError as exc:
        raise AuditContractError(f"invalid Audit YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise AuditContractError("Audit section must be a YAML mapping")
    task = parse_contract(text)
    target = str(raw.get("target", ""))
    root = Path(repo_root).resolve()
    path = (root / target).resolve()
    if (
        not target
        or Path(target).is_absolute()
        or not path.is_relative_to(root)
        or not path.is_file()
    ):
        raise AuditContractError("target must be an existing repo-relative path")

    def strings(name: str, required: bool = True) -> tuple[str, ...]:
        value = raw.get(name)
        if (
            not isinstance(value, list)
            or (required and not value)
            or not all(isinstance(item, str) and item for item in value)
        ):
            raise AuditContractError(f"{name} must be a non-empty list of strings")
        return tuple(value)

    def route(name: str) -> dict[str, str]:
        value = raw.get(name)
        if not isinstance(value, dict) or not all(
            isinstance(value.get(key), str) and value[key] for key in ("model", "profile")
        ):
            raise AuditContractError(f"{name} requires model and profile")
        return {"model": value["model"], "profile": value["profile"]}

    required = ("kind", "sandbox", "network", "credentials", "authority")
    missing = [name for name in required if not raw.get(name)]
    if missing:
        raise AuditContractError("missing frozen safety field(s): " + ", ".join(missing))
    numeric = {
        name: raw.get(name)
        for name in (
            "stagnation_rounds",
            "fingerprint_recurrence_halt",
            "max_files_changed",
            "max_changed_lines",
            "max_total_diff_bytes",
            "max_tokens_per_turn",
        )
    }
    if any(not isinstance(value, int) or value <= 0 for value in numeric.values()):
        raise AuditContractError("audit numeric caps/reservations must be positive integers")
    max_rounds = raw.get("max_rounds", 10)
    if not isinstance(max_rounds, int) or max_rounds < 1:
        raise AuditContractError("max_rounds must be >= 1")
    return AuditContract(
        task,
        target,
        str(raw["kind"]),
        strings("allowed_paths"),
        strings("forbidden_surfaces", False),
        strings("required_checks"),
        route("executor"),
        route("auditor"),
        max_rounds,
        **numeric,
        sandbox=str(raw["sandbox"]),
        network=str(raw["network"]),
        credentials=str(raw["credentials"]),
        authority=str(raw["authority"]),
    )


def validate_audit_contract(
    contract: AuditContract,
    *,
    repo_root: str | Path,
    attenuation: CxAttenuationAttestation | None = None,
) -> list[str]:
    validation = validate_contract(contract.task, repo_root=repo_root)
    problems = list(validation.problems)
    if not isinstance(attenuation, CxAttenuationAttestation):
        problems.append("cx credential attenuation is not verified")
    if (
        contract.network != "disabled"
        or contract.credentials != "absent"
        or contract.authority != "local-checkpoint-only"
    ):
        problems.append(
            "direct audit loop requires network=disabled, credentials=absent, authority=local-checkpoint-only"
        )
    return problems


def scope_precheck(
    contract: AuditContract, changed: dict[str, tuple[int, int]], *, diff_bytes: int
) -> list[str]:
    problems: list[str] = []
    if any(
        not any(fnmatch.fnmatch(path, rule) for rule in contract.allowed_paths) for path in changed
    ):
        problems.append("changed path outside allowed_paths")
    if any(
        any(fnmatch.fnmatch(path, rule) for rule in contract.forbidden_surfaces) for path in changed
    ):
        problems.append("changed path matches forbidden_surfaces")
    lines = sum(added + deleted for added, deleted in changed.values())
    if len(changed) > contract.max_files_changed:
        problems.append("max_files_changed exceeded")
    if lines > contract.max_changed_lines:
        problems.append("max_changed_lines exceeded")
    if diff_bytes > contract.max_total_diff_bytes:
        problems.append("max_total_diff_bytes exceeded")
    return problems
