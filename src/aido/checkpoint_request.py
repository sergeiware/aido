"""Build and spend evidence-complete autonomous checkpoint requests."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

REQUEST_VERSION = 2
DEFAULT_VERIFIER_COMMAND = ("provenance-commit", "--checkpoint-request")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_OID_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")


class CheckpointRequestError(RuntimeError):
    """A checkpoint request could not be built or spent safely."""


class CheckpointScopeError(CheckpointRequestError):
    """The real Git worktree contains a path outside the frozen scope."""


class CheckpointRefused(CheckpointRequestError):
    """The checkpoint verifier refused or malformed its response."""


def _non_negative_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _digest(value: object, name: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{name} must be a SHA-256 digest")


def _relative_path(value: object, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty repo-relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a non-empty repo-relative path")


@dataclass(frozen=True)
class CheckAttestation:
    check_id: str
    argv_digest: str
    exit_code: int
    output_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.check_id, str) or not self.check_id:
            raise ValueError("check_id must be non-empty")
        _digest(self.argv_digest, "argv_digest")
        if isinstance(self.exit_code, bool) or not isinstance(self.exit_code, int):
            raise TypeError("exit_code must be an integer")
        _digest(self.output_digest, "output_digest")


@dataclass(frozen=True)
class AuditorAttestation:
    write_target: str
    document_digest: str
    round_section_digest: str
    schema_valid: bool
    prior_rounds_unchanged: bool

    def __post_init__(self) -> None:
        _relative_path(self.write_target, "write_target")
        _digest(self.document_digest, "document_digest")
        _digest(self.round_section_digest, "round_section_digest")
        if not isinstance(self.schema_valid, bool):
            raise TypeError("schema_valid must be a boolean")
        if not isinstance(self.prior_rounds_unchanged, bool):
            raise TypeError("prior_rounds_unchanged must be a boolean")


@dataclass(frozen=True)
class CapUsage:
    files_changed: int
    changed_lines: int
    cumulative_diff_bytes: int

    def __post_init__(self) -> None:
        _non_negative_int(self.files_changed, "files_changed")
        _non_negative_int(self.changed_lines, "changed_lines")
        _non_negative_int(self.cumulative_diff_bytes, "cumulative_diff_bytes")


@dataclass(frozen=True)
class LeaseProof:
    lease_id: str
    holder_pid: int
    holder_start_time: float
    _release_functions: ClassVar[dict[tuple[str, int, float], Callable[[], None]]] = {}
    _release_lock: ClassVar[threading.Lock] = threading.Lock()

    def __post_init__(self) -> None:
        if not isinstance(self.lease_id, str) or not self.lease_id:
            raise ValueError("lease_id must be non-empty")
        if (
            isinstance(self.holder_pid, bool)
            or not isinstance(self.holder_pid, int)
            or self.holder_pid < 1
        ):
            raise ValueError("holder_pid must be a positive integer")
        if (
            isinstance(self.holder_start_time, bool)
            or not isinstance(self.holder_start_time, int | float)
            or not math.isfinite(self.holder_start_time)
            or self.holder_start_time <= 0
        ):
            raise ValueError("holder_start_time must be a positive finite number")

    def bind_release(self, release_fn: Callable[[], None]) -> None:
        """Bind this proof to the run-scoped lease manager that can release it."""
        if not callable(release_fn):
            raise TypeError("release_fn must be callable")
        with self._release_lock:
            self._release_functions[self._identity()] = release_fn

    def _identity(self) -> tuple[str, int, float]:
        return (self.lease_id, self.holder_pid, self.holder_start_time)

    def release(self) -> None:
        """Release the worktree lease through its run-scoped lease manager."""
        with self._release_lock:
            release_fn = self._release_functions.pop(self._identity(), None)
        if release_fn is None:
            raise CheckpointRequestError("lease has no bound release interface")
        release_fn()


@dataclass(frozen=True)
class Usage:
    """Reported actor usage; provider totals are nullable only when unavailable."""

    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    wall_clock_seconds: float
    reasoning_output_tokens: int | None = None
    availability: str = "COMPLETE"

    def __post_init__(self) -> None:
        if self.availability not in {"COMPLETE", "PARTIAL", "UNAVAILABLE"}:
            raise ValueError("usage availability is invalid")
        if self.availability == "PARTIAL":
            # PARTIAL is an aggregate-only state: actor observations are atomic.
            pass
        reported = (
            self.input_tokens,
            self.output_tokens,
            self.reasoning_output_tokens,
            self.cost_usd,
        )
        if self.availability == "UNAVAILABLE":
            if any(value is not None for value in reported):
                raise ValueError("unavailable usage must not contain provider totals")
        else:
            if self.input_tokens is None or self.output_tokens is None:
                raise ValueError("available usage requires input and output tokens")
            _non_negative_int(self.input_tokens, "input_tokens")
            _non_negative_int(self.output_tokens, "output_tokens")
            if self.reasoning_output_tokens is not None:
                _non_negative_int(self.reasoning_output_tokens, "reasoning_output_tokens")
            if self.cost_usd is not None and (
                isinstance(self.cost_usd, bool)
                or not isinstance(self.cost_usd, int | float)
                or not math.isfinite(self.cost_usd)
                or self.cost_usd < 0
            ):
                raise ValueError("cost_usd must be a non-negative finite number")
        if (
            isinstance(self.wall_clock_seconds, bool)
            or not isinstance(self.wall_clock_seconds, int | float)
            or not math.isfinite(self.wall_clock_seconds)
            or self.wall_clock_seconds < 0
        ):
            raise ValueError("wall_clock_seconds must be a non-negative finite number")

    @classmethod
    def unavailable(cls, wall_clock_seconds: float) -> Usage:
        return cls(None, None, None, wall_clock_seconds, None, "UNAVAILABLE")


def aggregate_usage(fixer: Usage, auditor: Usage) -> Usage:
    """Aggregate only complete observations without manufacturing missing values."""
    if not isinstance(fixer, Usage) or not isinstance(auditor, Usage):
        raise TypeError("actor usage must be Usage")
    complete = [item for item in (fixer, auditor) if item.availability == "COMPLETE"]
    elapsed = fixer.wall_clock_seconds + auditor.wall_clock_seconds
    if not complete:
        return Usage(None, None, None, elapsed, None, "UNAVAILABLE")
    availability = "COMPLETE" if len(complete) == 2 else "PARTIAL"
    reasoning = (
        sum(item.reasoning_output_tokens for item in complete)  # type: ignore[arg-type]
        if all(item.reasoning_output_tokens is not None for item in complete)
        else None
    )
    cost = (
        sum(item.cost_usd for item in complete)  # type: ignore[arg-type]
        if all(item.cost_usd is not None for item in complete)
        else None
    )
    return Usage(
        sum(item.input_tokens for item in complete),  # type: ignore[arg-type]
        sum(item.output_tokens for item in complete),  # type: ignore[arg-type]
        cost,
        elapsed,
        reasoning,
        availability,
    )


def is_usage_outlier(usage: Usage) -> bool:
    """Outlier evidence is informational and deliberately has a strict boundary."""
    if not isinstance(usage, Usage):
        raise TypeError("usage must be Usage")
    return usage.availability == "COMPLETE" and (usage.output_tokens or 0) > 200_000


@dataclass(frozen=True)
class CheckpointRequest:
    request_version: int
    run_id: str
    round: int
    parent_sha: str
    staged_tree: str
    contract_hash: str
    allowed_paths: tuple[str, ...]
    forbidden_surfaces: tuple[str, ...]
    oracle_hashes: dict[str, str]
    checks: tuple[CheckAttestation, ...]
    auditor: AuditorAttestation
    caps: CapUsage
    lease: LeaseProof
    usage: Usage
    fixer_usage: Usage | None = None
    auditor_usage: Usage | None = None

    def __post_init__(self) -> None:
        if self.request_version != REQUEST_VERSION:
            raise ValueError("unsupported checkpoint request version")
        if not isinstance(self.parent_sha, str) or not _GIT_OID_RE.fullmatch(self.parent_sha):
            raise ValueError("parent_sha must be a Git object id")
        if not isinstance(self.staged_tree, str) or not _GIT_OID_RE.fullmatch(self.staged_tree):
            raise ValueError("staged_tree must be a Git object id")
        _validate_request_evidence(
            run_id=self.run_id,
            round_number=self.round,
            contract_hash=self.contract_hash,
            allowed_paths=self.allowed_paths,
            forbidden_surfaces=self.forbidden_surfaces,
            oracle_hashes=self.oracle_hashes,
            checks=self.checks,
            auditor=self.auditor,
            caps=self.caps,
            lease=self.lease,
            usage=self.usage,
            fixer_usage=self.fixer_usage,
            auditor_usage=self.auditor_usage,
        )


@dataclass(frozen=True)
class CheckpointResult:
    commit_sha: str
    request_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.commit_sha, str) or not _GIT_OID_RE.fullmatch(self.commit_sha):
            raise ValueError("commit_sha must be a Git object id")
        _digest(self.request_digest, "request_digest")


def validate_oracle_hashes(value: object) -> None:
    """Validate the field-by-field oracle map captured from real files."""
    if not isinstance(value, dict):
        raise TypeError("oracle_hashes must be a mapping")
    for path, digest in value.items():
        _relative_path(path, "oracle_hashes key")
        _digest(digest, f"oracle_hashes[{path!r}]")


def _validate_request_evidence(
    *,
    run_id: object,
    round_number: object,
    contract_hash: object,
    allowed_paths: object,
    forbidden_surfaces: object,
    oracle_hashes: object,
    checks: object,
    auditor: object,
    caps: object,
    lease: object,
    usage: object,
    fixer_usage: object = None,
    auditor_usage: object = None,
) -> None:
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be non-empty")
    if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number < 1:
        raise ValueError("round must be a positive integer")
    _digest(contract_hash, "contract_hash")
    if not isinstance(allowed_paths, tuple) or not allowed_paths:
        raise ValueError("allowed_paths must be a non-empty tuple")
    for index, path in enumerate(allowed_paths):
        _relative_path(path, f"allowed_paths[{index}]")
    if not isinstance(forbidden_surfaces, tuple):
        raise TypeError("forbidden_surfaces must be a tuple")
    for index, path in enumerate(forbidden_surfaces):
        _relative_path(path, f"forbidden_surfaces[{index}]")
    validate_oracle_hashes(oracle_hashes)
    if not isinstance(checks, tuple) or not checks:
        raise ValueError("checks must be a non-empty tuple")
    if not all(isinstance(item, CheckAttestation) for item in checks):
        raise TypeError("checks must contain CheckAttestation values")
    if len({item.check_id for item in checks}) != len(checks):
        raise ValueError("check attestations must have unique check_id values")
    for value, expected, name in (
        (auditor, AuditorAttestation, "auditor"),
        (caps, CapUsage, "caps"),
        (lease, LeaseProof, "lease"),
        (usage, Usage, "usage"),
    ):
        if not isinstance(value, expected):
            raise TypeError(f"{name} must be a {expected.__name__}")
    if not isinstance(fixer_usage, Usage) or not isinstance(auditor_usage, Usage):
        raise TypeError("v2 checkpoint requests require actor usage")
    if fixer_usage.availability == "PARTIAL" or auditor_usage.availability == "PARTIAL":
        raise ValueError("actor usage cannot be partial")
    if usage != aggregate_usage(fixer_usage, auditor_usage):
        raise ValueError("aggregate usage does not match actor usage")


def _git(worktree: Path, *args: str, binary: bool = False) -> str | bytes:
    result = subprocess.run(
        ["git", *args],
        cwd=worktree,
        capture_output=True,
        check=False,
        text=not binary,
    )
    if result.returncode:
        error = result.stderr if not binary else result.stderr.decode(errors="replace")
        raise CheckpointRequestError(f"git {' '.join(args)} failed: {error.strip()}")
    return result.stdout


def _changed_paths(worktree: Path) -> tuple[str, ...]:
    tracked = cast(
        bytes,
        _git(worktree, "diff", "--name-only", "--no-renames", "-z", "HEAD", binary=True),
    )
    untracked = cast(
        bytes,
        _git(worktree, "ls-files", "--others", "--exclude-standard", "-z", binary=True),
    )
    paths = {item.decode("utf-8") for item in (tracked + untracked).split(b"\0") if item}
    return tuple(sorted(paths))


def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def stage_allowed_paths(
    worktree: str | Path,
    *,
    allowed_paths: tuple[str, ...],
    forbidden_surfaces: tuple[str, ...],
) -> tuple[str, ...]:
    """Verify the real worktree scope, then stage only the verified paths."""
    if not isinstance(allowed_paths, tuple) or not allowed_paths:
        raise ValueError("allowed_paths must be a non-empty tuple")
    for index, path in enumerate(allowed_paths):
        _relative_path(path, f"allowed_paths[{index}]")
    if not isinstance(forbidden_surfaces, tuple):
        raise TypeError("forbidden_surfaces must be a tuple")
    for index, path in enumerate(forbidden_surfaces):
        _relative_path(path, f"forbidden_surfaces[{index}]")
    root = Path(worktree).resolve()
    paths = _changed_paths(root)
    outside = tuple(path for path in paths if not _matches(path, allowed_paths))
    forbidden = tuple(path for path in paths if _matches(path, forbidden_surfaces))
    violations = tuple(sorted(set(outside + forbidden)))
    if violations:
        raise CheckpointScopeError(
            "refusing to stage path(s) outside checkpoint scope: " + ", ".join(violations)
        )
    if paths:
        _git(root, "add", "-A", "--", *paths)
    return paths


def build_checkpoint_request(
    *,
    worktree: str | Path,
    run_id: str,
    round_number: int,
    contract_hash: str,
    allowed_paths: tuple[str, ...],
    forbidden_surfaces: tuple[str, ...],
    oracle_hashes: dict[str, str],
    checks: tuple[CheckAttestation, ...],
    auditor: AuditorAttestation,
    caps: CapUsage,
    lease: LeaseProof,
    usage: Usage,
    fixer_usage: Usage | None = None,
    auditor_usage: Usage | None = None,
) -> CheckpointRequest:
    """Stage the frozen scope and build one request from real round evidence."""
    _validate_request_evidence(
        run_id=run_id,
        round_number=round_number,
        contract_hash=contract_hash,
        allowed_paths=allowed_paths,
        forbidden_surfaces=forbidden_surfaces,
        oracle_hashes=oracle_hashes,
        checks=checks,
        auditor=auditor,
        caps=caps,
        lease=lease,
        usage=usage,
        fixer_usage=fixer_usage,
        auditor_usage=auditor_usage,
    )
    root = Path(worktree).resolve()
    stage_allowed_paths(root, allowed_paths=allowed_paths, forbidden_surfaces=forbidden_surfaces)
    parent_sha = cast(str, _git(root, "rev-parse", "HEAD"))
    staged_tree = cast(str, _git(root, "write-tree"))
    return CheckpointRequest(
        request_version=REQUEST_VERSION,
        run_id=run_id,
        round=round_number,
        parent_sha=parent_sha.strip(),
        staged_tree=staged_tree.strip(),
        contract_hash=contract_hash,
        allowed_paths=allowed_paths,
        forbidden_surfaces=forbidden_surfaces,
        oracle_hashes=dict(oracle_hashes),
        checks=checks,
        auditor=auditor,
        caps=caps,
        lease=lease,
        usage=usage,
        fixer_usage=fixer_usage,
        auditor_usage=auditor_usage,
    )


def request_digest(request: CheckpointRequest) -> str:
    """Return the verifier-compatible canonical SHA-256 request digest."""
    if not isinstance(request, CheckpointRequest):
        raise TypeError("request must be a CheckpointRequest")
    canonical = json.dumps(asdict(request), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def _json_value(value: object) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


def spend_checkpoint_request(
    token: object,
    request: CheckpointRequest,
    *,
    worktree: str | Path,
    command: tuple[str, ...] = DEFAULT_VERIFIER_COMMAND,
) -> CheckpointResult:
    """Send token and request on stdin; return only a verified commit result."""
    if not isinstance(request, CheckpointRequest):
        raise TypeError("request must be a CheckpointRequest")
    if not command or not all(isinstance(part, str) and part for part in command):
        raise ValueError("command must be a non-empty argv tuple")
    payload = json.dumps({"token": _json_value(token), "request": asdict(request)})
    try:
        completed = subprocess.run(
            command,
            cwd=Path(worktree).resolve(),
            input=payload,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError as exc:
        raise CheckpointRefused(f"checkpoint verifier could not execute: {exc}") from exc
    if completed.returncode:
        reason = completed.stderr.strip() or completed.stdout.strip()
        if not reason:
            reason = f"checkpoint verifier exited {completed.returncode}"
        raise CheckpointRefused(reason)
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines or not _GIT_OID_RE.fullmatch(lines[-1]):
        raise CheckpointRefused("checkpoint verifier returned no valid commit SHA")
    commit_sha = lines[-1]
    head = cast(str, _git(Path(worktree).resolve(), "rev-parse", "HEAD"))
    if head.strip() != commit_sha:
        raise CheckpointRefused("checkpoint verifier returned a SHA other than worktree HEAD")
    return CheckpointResult(commit_sha, request_digest(request))
