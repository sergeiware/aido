from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from aido.checkpoint_request import (
    AuditorAttestation,
    CapUsage,
    CheckAttestation,
    CheckpointRefused,
    CheckpointScopeError,
    LeaseProof,
    Usage,
    aggregate_usage,
    build_checkpoint_request,
    request_digest,
    spend_checkpoint_request,
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "allowed.txt").write_text("initial\n", encoding="utf-8")
    (repo / "outside.txt").write_text("initial\n", encoding="utf-8")
    _git(repo, "add", "allowed.txt", "outside.txt")
    _git(repo, "commit", "--no-verify", "-qm", "initial")
    return repo


def _checks() -> tuple[CheckAttestation, ...]:
    return (CheckAttestation("check", "a" * 64, 0, "b" * 64),)


def _auditor() -> AuditorAttestation:
    return AuditorAttestation(
        "allowed.txt",
        "c" * 64,
        "d" * 64,
        schema_valid=True,
        prior_rounds_unchanged=True,
    )


def _lease() -> LeaseProof:
    return LeaseProof("lease-1", 1234, 42.5)


def _usage() -> Usage:
    return Usage(input_tokens=10, output_tokens=4, cost_usd=0.02, wall_clock_seconds=1.5)


def _build(repo: Path):
    return build_checkpoint_request(
        worktree=repo,
        run_id="run-1",
        round_number=1,
        contract_hash="e" * 64,
        allowed_paths=("allowed.txt",),
        forbidden_surfaces=(".github/**",),
        oracle_hashes={"outside.txt": "f" * 64},
        checks=_checks(),
        auditor=_auditor(),
        caps=CapUsage(files_changed=1, changed_lines=2, cumulative_diff_bytes=8),
        lease=_lease(),
        usage=aggregate_usage(_usage(), _usage()),
        fixer_usage=_usage(),
        auditor_usage=_usage(),
    )


def test_build_stages_only_allowed_paths_and_uses_real_git_tree(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    parent = _git(repo, "rev-parse", "HEAD")
    (repo / "allowed.txt").write_text("changed\n", encoding="utf-8")

    request = _build(repo)

    assert request.parent_sha == parent
    assert request.staged_tree == _git(repo, "write-tree")
    assert _git(repo, "diff", "--cached", "--name-only") == "allowed.txt"
    assert request.checks == _checks()
    assert request.auditor == _auditor()
    assert request.oracle_hashes == {"outside.txt": "f" * 64}
    expected = json.dumps(asdict(request), sort_keys=True, separators=(",", ":")).encode()
    import hashlib

    assert request_digest(request) == hashlib.sha256(expected).hexdigest()


def test_build_refuses_outside_path_before_mutating_index(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "allowed.txt").write_text("allowed change\n", encoding="utf-8")
    (repo / "outside.txt").write_text("outside change\n", encoding="utf-8")

    with pytest.raises(CheckpointScopeError, match="outside.txt"):
        _build(repo)

    assert _git(repo, "diff", "--cached", "--name-only") == ""


def test_build_rejects_invalid_evidence_before_mutating_index(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "allowed.txt").write_text("allowed change\n", encoding="utf-8")

    with pytest.raises(ValueError, match="contract_hash"):
        build_checkpoint_request(
            worktree=repo,
            run_id="run-1",
            round_number=1,
            contract_hash="not-a-digest",
            allowed_paths=("allowed.txt",),
            forbidden_surfaces=(),
            oracle_hashes={},
            checks=_checks(),
            auditor=_auditor(),
            caps=CapUsage(1, 1, 1),
            lease=_lease(),
            usage=_usage(),
        )

    assert _git(repo, "diff", "--cached", "--name-only") == ""


def test_checkpoint_request_v2_refuses_incomplete_actor_usage(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    with pytest.raises(TypeError, match="actor usage"):
        build_checkpoint_request(
            worktree=repo,
            run_id="run-1",
            round_number=1,
            contract_hash="e" * 64,
            allowed_paths=("allowed.txt",),
            forbidden_surfaces=(),
            oracle_hashes={},
            checks=_checks(),
            auditor=_auditor(),
            caps=CapUsage(1, 1, 1),
            lease=_lease(),
            usage=_usage(),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": None,
            "wall_clock_seconds": 1,
            "availability": "UNAVAILABLE",
        },
        {"input_tokens": None, "output_tokens": 1, "cost_usd": None, "wall_clock_seconds": 1},
        {
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": None,
            "wall_clock_seconds": 1,
            "availability": "unknown",
        },
    ],
)
def test_usage_rejects_invalid_availability_value_combinations(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        Usage(**kwargs)  # type: ignore[arg-type]


def test_spend_sends_token_on_stdin_and_returns_real_commit_sha(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "allowed.txt").write_text("changed\n", encoding="utf-8")
    request = _build(repo)
    verifier = tmp_path / "verifier.py"
    verifier.write_text(
        """\
import json
import subprocess
import sys

payload = json.load(sys.stdin)
assert payload["token"] == {"opaque": "token"}
assert payload["request"]["staged_tree"] == subprocess.run(
    ["git", "write-tree"], check=True, capture_output=True, text=True
).stdout.strip()
subprocess.run(["git", "commit", "--no-verify", "-qm", "checkpoint"], check=True)
print(subprocess.run(
    ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
).stdout.strip())
""",
        encoding="utf-8",
    )

    result = spend_checkpoint_request(
        {"opaque": "token"},
        request,
        worktree=repo,
        command=(sys.executable, str(verifier)),
    )

    assert result.commit_sha == _git(repo, "rev-parse", "HEAD")
    assert result.request_digest == request_digest(request)
    assert _git(repo, "rev-list", "--count", "HEAD") == "2"


def test_spend_refusal_preserves_reason_and_creates_no_commit(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    before = _git(repo, "rev-parse", "HEAD")
    (repo / "allowed.txt").write_text("changed\n", encoding="utf-8")
    request = _build(repo)
    verifier = tmp_path / "refuse.py"
    verifier.write_text(
        'import sys\nprint("tree attestation refused", file=sys.stderr)\nraise SystemExit(2)\n',
        encoding="utf-8",
    )

    with pytest.raises(CheckpointRefused, match="tree attestation refused"):
        spend_checkpoint_request(
            {"opaque": "token"},
            request,
            worktree=repo,
            command=(sys.executable, str(verifier)),
        )

    assert _git(repo, "rev-parse", "HEAD") == before


def test_spend_refuses_v2_digest_or_head_mismatch(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "allowed.txt").write_text("changed\n", encoding="utf-8")
    request = _build(repo)
    verifier = tmp_path / "wrong-head.py"
    verifier.write_text('print("a" * 40)\n', encoding="utf-8")

    with pytest.raises(CheckpointRefused, match="other than worktree HEAD"):
        spend_checkpoint_request(
            {"opaque": "token"},
            request,
            worktree=repo,
            command=(sys.executable, str(verifier)),
        )


@pytest.mark.parametrize(
    "constructor",
    [
        lambda: CheckAttestation("check", "short", 0, "b" * 64),
        lambda: AuditorAttestation("/absolute", "c" * 64, "d" * 64, True, True),
        lambda: CapUsage(-1, 0, 0),
        lambda: LeaseProof("", 1, 1.0),
        lambda: Usage(0, 0, -0.1, 0.0),
    ],
)
def test_evidence_types_reject_absent_or_invalid_sources(constructor) -> None:
    with pytest.raises((TypeError, ValueError)):
        constructor()
