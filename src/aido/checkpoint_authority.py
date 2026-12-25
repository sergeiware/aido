"""Fail-closed preflight for the external checkpoint-authority owner."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ENVELOPE_FIELDS = frozenset(
    {
        "schema_version",
        "authority_id",
        "run_id",
        "repository",
        "worktree",
        "contract_hash",
        "issued_at",
        "expires_at",
        "max_rounds",
        "capability",
    }
)
_EXPECTED_FIELDS = frozenset(
    {"run_id", "repository", "worktree", "contract_hash", "max_rounds", "expected_round"}
)
_VALIDATION_FIELDS = frozenset(
    {
        "schema_version",
        "valid",
        "authority_id",
        "run_id",
        "repository",
        "worktree",
        "contract_hash",
        "max_rounds",
        "expected_round",
        "expires_at",
        "state",
    }
)


class CheckpointAuthorityError(RuntimeError):
    """An authority must not be used for model dispatch."""


def canonical_repository(worktree: str | Path) -> str:
    root = Path(worktree).resolve()
    result = subprocess.run(
        ["git", "config", "--get", "remote.origin.url"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode not in {0, 1}:
        raise CheckpointAuthorityError("cannot derive checkpoint repository binding")
    return result.stdout.strip() or str(root)


def read_checkpoint_authority_file(path: str | Path) -> dict[str, Any]:
    """Read a single safe authority document without including it in an error."""
    supplied = Path(path)
    try:
        supplied_stat = os.lstat(supplied)
        if stat.S_ISLNK(supplied_stat.st_mode) or not hasattr(os, "O_NOFOLLOW"):
            raise CheckpointAuthorityError("checkpoint authority file is unsafe")
        canonical = supplied.resolve(strict=True)
        before = os.lstat(canonical)
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise CheckpointAuthorityError("checkpoint authority file is unsafe")
        if before.st_uid != os.geteuid() or before.st_mode & (
            stat.S_IXUSR | stat.S_IRWXG | stat.S_IRWXO
        ):
            raise CheckpointAuthorityError("checkpoint authority file is unsafe")
        if not before.st_mode & stat.S_IRUSR:
            raise CheckpointAuthorityError("checkpoint authority file is unsafe")
        flags = os.O_RDONLY | os.O_NOFOLLOW
        fd = os.open(canonical, flags)
        try:
            after = os.fstat(fd)
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino) or not stat.S_ISREG(
                after.st_mode
            ):
                raise CheckpointAuthorityError(
                    "checkpoint authority file changed during inspection"
                )
            raw = os.read(fd, 65_537)
        finally:
            os.close(fd)
    except (OSError, ValueError) as exc:
        raise CheckpointAuthorityError(
            "checkpoint authority file is unavailable or unsafe"
        ) from exc
    if len(raw) > 65_536:
        raise CheckpointAuthorityError("checkpoint authority file is oversized")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointAuthorityError("checkpoint authority file is malformed") from exc
    if not isinstance(value, dict):
        raise CheckpointAuthorityError("checkpoint authority file is malformed")
    return value


def validate_checkpoint_authority(
    envelope: object,
    *,
    run_id: str,
    repository: str,
    worktree: str | Path,
    contract_hash: str,
    max_rounds: int,
    expected_round: int,
    command: tuple[str, ...] = ("provenance-commit", "--checkpoint-authority-validate"),
) -> dict[str, Any]:
    """Validate the exact owner envelope non-consumingly; never log its capability."""
    root = str(Path(worktree).resolve())
    expected = {
        "run_id": run_id,
        "repository": repository,
        "worktree": root,
        "contract_hash": contract_hash,
        "max_rounds": max_rounds,
        "expected_round": expected_round,
    }
    if (
        not isinstance(envelope, dict)
        or set(envelope) != _ENVELOPE_FIELDS
        or envelope.get("schema_version") != "aido-checkpoint-authority/1"
        or not all(
            isinstance(envelope.get(key), str) and envelope[key]
            for key in _ENVELOPE_FIELDS - {"schema_version", "max_rounds", "capability"}
        )
        or envelope.get("capability") is None
        or not isinstance(envelope.get("max_rounds"), int)
        or isinstance(envelope["max_rounds"], bool)
        or envelope["max_rounds"] < 1
        or not all(
            isinstance(value, str) and value
            for key, value in expected.items()
            if key not in {"max_rounds", "expected_round"}
        )
        or not isinstance(max_rounds, int)
        or not isinstance(expected_round, int)
        or isinstance(max_rounds, bool)
        or isinstance(expected_round, bool)
        or expected_round < 1
        or expected_round > max_rounds
    ):
        raise CheckpointAuthorityError("checkpoint authority binding is invalid")
    try:
        issued = datetime.fromisoformat(envelope["issued_at"])
        expires = datetime.fromisoformat(envelope["expires_at"])
        now = datetime.now(UTC)
        if (
            issued.tzinfo is None
            or expires.tzinfo is None
            or issued > now
            or expires <= issued
            or expires <= now
        ):
            raise ValueError
    except (AttributeError, ValueError) as exc:
        raise CheckpointAuthorityError("checkpoint authority timestamps are invalid") from exc
    if any(envelope[key] != expected[key] for key in _EXPECTED_FIELDS - {"expected_round"}):
        raise CheckpointAuthorityError("checkpoint authority binding mismatch")
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            input=json.dumps({"envelope": envelope, "expected": expected}),
            capture_output=True,
            check=False,
            text=True,
        )
        response = json.loads(completed.stdout)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointAuthorityError("checkpoint authority validator is unavailable") from exc
    if (
        completed.returncode != 0
        or not isinstance(response, dict)
        or set(response) != _VALIDATION_FIELDS
    ):
        raise CheckpointAuthorityError("checkpoint authority validator refused the grant")
    if (
        response.get("schema_version") != "aido-checkpoint-authority-validation/1"
        or response.get("valid") is not True
        or response.get("state") != "active"
        or any(response.get(key) != value for key, value in expected.items())
        or response.get("authority_id") != envelope["authority_id"]
        or response.get("expires_at") != envelope["expires_at"]
    ):
        raise CheckpointAuthorityError("checkpoint authority validator returned invalid evidence")
    return response
