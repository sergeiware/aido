"""Immutable, owner-private bootstrap records for durable audit runs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from aido.checkpoint_request import validate_oracle_hashes
from aido.cx_attenuation import (
    CxAttenuationAttestation,
    CxAttenuationError,
    attestation_from_payload,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_OID = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_FIELDS_V1 = {
    "schema_version",
    "run_id",
    "worktree",
    "contract_path",
    "base_sha",
    "contract_hash",
    "original_oracle_hashes",
    "max_rounds",
    "pause_ttl_seconds",
    "created_at",
    "checkpoint_authority",
}
_FIELDS_V2 = _FIELDS_V1 | {"cx_attenuation_attestation"}


class AuditRunManifestError(RuntimeError):
    """A manifest cannot safely supply executable audit runtime state."""


def _aido_home() -> Path:
    return Path(os.environ.get("AIDO_HOME") or (Path.home() / ".aido")).expanduser()


def _registry_dir() -> Path:
    return _aido_home() / "audit-runs"


def _json_value(value: object) -> bool:
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return False
    return True


@dataclass(frozen=True)
class AuditRunManifestV1:
    """Legacy bootstrap record retained only for explicit resume refusal."""

    schema_version: Literal[1]
    run_id: str
    worktree: str
    contract_path: str
    base_sha: str
    contract_hash: str
    original_oracle_hashes: dict[str, str]
    max_rounds: int
    pause_ttl_seconds: float
    created_at: str
    checkpoint_authority: object

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError("unsupported audit run manifest version")
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValueError("run_id must be non-empty")
        root = Path(self.worktree)
        if not root.is_absolute():
            raise ValueError("worktree must be an absolute path")
        path = Path(self.contract_path)
        if not self.contract_path or path.is_absolute() or ".." in path.parts:
            raise ValueError("contract_path must be a repo-relative path")
        if not isinstance(self.base_sha, str) or not _GIT_OID.fullmatch(self.base_sha):
            raise ValueError("base_sha must be a full Git object id")
        if not isinstance(self.contract_hash, str) or not _SHA256.fullmatch(self.contract_hash):
            raise ValueError("contract_hash must be a SHA-256 digest")
        validate_oracle_hashes(self.original_oracle_hashes)
        if (
            isinstance(self.max_rounds, bool)
            or not isinstance(self.max_rounds, int)
            or self.max_rounds < 1
        ):
            raise ValueError("max_rounds must be a positive integer")
        if (
            isinstance(self.pause_ttl_seconds, bool)
            or not isinstance(self.pause_ttl_seconds, int | float)
            or self.pause_ttl_seconds <= 0
            or not math.isfinite(self.pause_ttl_seconds)
        ):
            raise ValueError("pause_ttl_seconds must be positive")
        try:
            timestamp = datetime.fromisoformat(self.created_at)
        except (AttributeError, ValueError) as exc:
            raise ValueError("created_at must be RFC3339") from exc
        if timestamp.tzinfo is None:
            raise ValueError("created_at must include a timezone")
        if not _json_value(self.checkpoint_authority):
            raise TypeError("checkpoint_authority must be JSON-serializable")

    @classmethod
    def new(
        cls,
        *,
        run_id: str,
        worktree: str | Path,
        contract_path: str | Path,
        base_sha: str,
        contract_hash: str,
        original_oracle_hashes: dict[str, str],
        max_rounds: int,
        pause_ttl_seconds: float,
        checkpoint_authority: object,
    ) -> AuditRunManifestV1:
        return cls(
            1,
            run_id,
            str(Path(worktree).resolve()),
            str(contract_path),
            base_sha,
            contract_hash,
            dict(original_oracle_hashes),
            max_rounds,
            pause_ttl_seconds,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            checkpoint_authority,
        )


@dataclass(frozen=True)
class AuditRunManifestV2:
    """Bootstrap facts plus the frozen credential-attenuation evidence tuple."""

    schema_version: Literal[2]
    run_id: str
    worktree: str
    contract_path: str
    base_sha: str
    contract_hash: str
    original_oracle_hashes: dict[str, str]
    max_rounds: int
    pause_ttl_seconds: float
    created_at: str
    checkpoint_authority: object
    cx_attenuation_attestation: CxAttenuationAttestation

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 2:
            raise ValueError("unsupported audit run manifest version")
        legacy_shape = AuditRunManifestV1(
            1,
            self.run_id,
            self.worktree,
            self.contract_path,
            self.base_sha,
            self.contract_hash,
            self.original_oracle_hashes,
            self.max_rounds,
            self.pause_ttl_seconds,
            self.created_at,
            self.checkpoint_authority,
        )
        del legacy_shape
        if not isinstance(self.cx_attenuation_attestation, CxAttenuationAttestation):
            raise TypeError("cx_attenuation_attestation must be validated evidence")

    @classmethod
    def new(
        cls,
        *,
        run_id: str,
        worktree: str | Path,
        contract_path: str | Path,
        base_sha: str,
        contract_hash: str,
        original_oracle_hashes: dict[str, str],
        max_rounds: int,
        pause_ttl_seconds: float,
        checkpoint_authority: object,
        cx_attenuation_attestation: CxAttenuationAttestation,
    ) -> AuditRunManifestV2:
        return cls(
            2,
            run_id,
            str(Path(worktree).resolve()),
            str(contract_path),
            base_sha,
            contract_hash,
            dict(original_oracle_hashes),
            max_rounds,
            pause_ttl_seconds,
            datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            checkpoint_authority,
            cx_attenuation_attestation,
        )


def manifest_path(run_id: str) -> Path:
    """Return the opaque owner-private filename for ``run_id``."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id must be non-empty")
    return _registry_dir() / f"{hashlib.sha256(run_id.encode()).hexdigest()}.json"


def _ensure_registry() -> Path:
    directory = _registry_dir()
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.chmod(directory, 0o700)
    except OSError as exc:
        raise AuditRunManifestError("cannot secure audit manifest registry") from exc
    return directory


def _decode(raw: bytes, requested_run_id: str) -> AuditRunManifestV2:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditRunManifestError("audit manifest is malformed") from exc
    if isinstance(value, dict) and value.get("schema_version") == 1 and set(value) == _FIELDS_V1:
        raise AuditRunManifestError("credential-attenuation evidence missing; start a new run")
    if not isinstance(value, dict) or set(value) != _FIELDS_V2:
        raise AuditRunManifestError("audit manifest has an unsupported field set")
    try:
        evidence = attestation_from_payload(value.pop("cx_attenuation_attestation"))
        manifest = AuditRunManifestV2(**value, cx_attenuation_attestation=evidence)
    except (CxAttenuationError, TypeError, ValueError) as exc:
        raise AuditRunManifestError("audit manifest is invalid") from exc
    if manifest.run_id != requested_run_id:
        raise AuditRunManifestError("audit manifest run id does not match requested run")
    root = Path(manifest.worktree).resolve()
    contract = (root / manifest.contract_path).resolve()
    if not contract.is_relative_to(root):
        raise AuditRunManifestError("audit manifest contract path escapes its worktree")
    return manifest


def create_manifest(manifest: AuditRunManifestV2) -> AuditRunManifestV2:
    """Exclusively create and read back an immutable owner-only manifest."""
    if not isinstance(manifest, AuditRunManifestV2):
        raise TypeError("manifest must be an AuditRunManifestV2")
    _ensure_registry()
    directory = _ensure_registry()
    target = manifest_path(manifest.run_id)
    payload = json.dumps(asdict(manifest), sort_keys=True, separators=(",", ":")).encode()
    temporary = directory / f".{uuid.uuid4().hex}.tmp"
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError as exc:
            raise AuditRunManifestError("audit manifest already exists for this run") from exc
        directory_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return load_manifest(manifest.run_id)


def load_manifest(run_id: str) -> AuditRunManifestV2:
    """Load one exact-schema manifest without exposing its authority value on error."""
    target = manifest_path(run_id)
    try:
        raw = target.read_bytes()
    except FileNotFoundError as exc:
        raise AuditRunManifestError(f"audit manifest is missing for run {run_id!r}") from exc
    except OSError as exc:
        raise AuditRunManifestError(f"cannot read audit manifest for run {run_id!r}") from exc
    return _decode(raw, run_id)


def delete_manifest(run_id: str) -> None:
    """Remove a terminal or expired record without accepting a raw path from callers."""
    try:
        manifest_path(run_id).unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise AuditRunManifestError(f"cannot delete audit manifest for run {run_id!r}") from exc


def validate_manifest_bindings(manifest: AuditRunManifestV2) -> Path:
    """Verify current filesystem/Git facts against the original persisted binding."""
    root = Path(manifest.worktree)
    if not root.is_dir():
        raise AuditRunManifestError(f"recorded worktree is missing: {root}")
    root = root.resolve()
    contract = (root / manifest.contract_path).resolve()
    if not contract.is_relative_to(root) or not contract.is_file():
        raise AuditRunManifestError(
            f"recorded contract is missing or outside worktree: {manifest.contract_path}"
        )
    try:
        current = hashlib.sha256(contract.read_bytes()).hexdigest()
    except OSError as exc:
        raise AuditRunManifestError(f"cannot hash contract: {manifest.contract_path}") from exc
    if current != manifest.contract_hash:
        raise AuditRunManifestError(f"contract digest mismatch: {manifest.contract_path}")
    result = subprocess.run(
        ["git", "cat-file", "-e", f"{manifest.base_sha}^{{commit}}"],
        cwd=root,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode:
        raise AuditRunManifestError(f"recorded base object is unreachable: {manifest.base_sha}")
    for relative, expected in manifest.original_oracle_hashes.items():
        artifact = (root / relative).resolve()
        if not artifact.is_relative_to(root) or not artifact.is_file():
            raise AuditRunManifestError(f"original oracle pin is missing: {relative}")
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
            raise AuditRunManifestError(f"original oracle pin digest mismatch: {relative}")
    return contract
