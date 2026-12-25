"""Tests for scripts/check_ruff_version_sync.py (TASK-0 ruff pin/rev gate)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_ruff_version_sync
from check_ruff_version_sync import check

PRECOMMIT_TEMPLATE = """\
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v{rev}
    hooks:
      - id: ruff-check
      - id: ruff-format
"""


def _write(root: Path, precommit_rev: str, pyproject_ruff_line: str) -> None:
    (root / ".pre-commit-config.yaml").write_text(PRECOMMIT_TEMPLATE.format(rev=precommit_rev))
    (root / "pyproject.toml").write_text(
        f"[project]\nname = 'x'\n[project.optional-dependencies]\ndev = [{pyproject_ruff_line}]\n"
    )


def test_given_matching_pins_when_checked_then_no_errors(tmp_path, monkeypatch):
    # Isolate the resolved-binary check from the real environment: tmp_path has
    # no .venv of its own, so resolved_ruff_version() falls back to
    # shutil.which("ruff") -- an ambient PATH lookup that can pick up whatever
    # ruff happens to be first on the CALLING shell's PATH (e.g. an unrelated
    # project's venv), not aido's own pin. Without pinning both shutil.which
    # and the resolved version here, this test's outcome depends on the
    # environment it happens to run in rather than on the code under test
    # (TASK-0/TASK-0).
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: "/fake/ruff")
    monkeypatch.setattr(
        "check_ruff_version_sync.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="ruff 0.16.0\n"),
    )
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')

    assert check(tmp_path) == []


def test_given_matching_binary_when_checked_then_resolves_once(tmp_path, monkeypatch):
    """AC-1: a matching binary must not incur a retry delay."""
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
    calls = 0

    def fake_run(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(returncode=0, stdout="ruff 0.16.0\n")

    monkeypatch.setattr("check_ruff_version_sync.subprocess.run", fake_run)
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: "/fake/ruff")
    monkeypatch.setattr("check_ruff_version_sync.time.sleep", lambda _: (_ for _ in ()).throw())

    assert check(tmp_path) == []
    assert calls == 1


def test_given_transient_binary_mismatch_when_checked_then_no_errors(tmp_path, monkeypatch):
    """AC-2: a version changed by a concurrent sync is tolerated once."""
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
    versions = iter(["0.15.6", "0.16.0"])
    delays: list[float] = []

    def fake_run(*_args, **_kwargs):
        return SimpleNamespace(returncode=0, stdout=f"ruff {next(versions)}\n")

    monkeypatch.setattr("check_ruff_version_sync.subprocess.run", fake_run)
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: "/fake/ruff")
    monkeypatch.setattr("check_ruff_version_sync.time.sleep", delays.append)

    assert check(tmp_path) == []
    assert delays == [check_ruff_version_sync.RUFF_VERSION_RETRY_DELAY_SECONDS]


def test_given_persistent_binary_mismatch_when_checked_then_existing_error(tmp_path, monkeypatch):
    """AC-3: retrying must not weaken a real stale-environment failure."""
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')

    monkeypatch.setattr(
        "check_ruff_version_sync.subprocess.run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="ruff 0.15.6\n"),
    )
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: "/fake/ruff")
    monkeypatch.setattr("check_ruff_version_sync.time.sleep", lambda _: None)

    expected_error = (
        "ruff-version-sync: pyproject.toml pins ruff 0.16.0 but the ruff binary that "
        "actually runs reports 0.15.6 -- the environment is stale. Run `uv sync --extra "
        "dev` to re-provision it. (ruff's default rule set changes across minor versions, "
        "so a skew changes which rules the gate enforces, not just the version string.)"
    )

    assert check(tmp_path) == [expected_error]


def test_given_absent_binary_when_checked_then_no_retry_or_error(tmp_path, monkeypatch):
    """AC-4: None remains an absent-binary result, not a mismatch to retry."""
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: None)
    monkeypatch.setattr("check_ruff_version_sync.time.sleep", lambda _: (_ for _ in ()).throw())

    assert check(tmp_path) == []


def test_given_absent_binary_on_retry_when_checked_then_original_mismatch_errors(
    tmp_path, monkeypatch
):
    """AC-4: a retry returning None does not hide the original concrete mismatch."""
    _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
    results = iter(
        [
            SimpleNamespace(returncode=0, stdout="ruff 0.15.6\n"),
            SimpleNamespace(returncode=1, stdout=""),
        ]
    )
    monkeypatch.setattr(
        "check_ruff_version_sync.subprocess.run", lambda *_args, **_kwargs: next(results)
    )
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: "/fake/ruff")
    monkeypatch.setattr("check_ruff_version_sync.time.sleep", lambda _: None)

    errors = check(tmp_path)

    assert len(errors) == 1
    assert "reports 0.15.6" in errors[0]


def test_given_mismatched_pins_when_checked_then_one_error(tmp_path, monkeypatch):
    # Isolate the pin comparison from the resolved-binary check: with no ruff
    # resolvable, the only thing that can produce an error is the pin mismatch.
    monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: None)
    _write(tmp_path, "0.16.0", '"ruff==0.15.21"')

    errors = check(tmp_path)

    assert len(errors) == 1
    assert "0.16.0" in errors[0]
    assert "0.15.21" in errors[0]


def test_given_floor_instead_of_pin_when_checked_then_error(tmp_path):
    _write(tmp_path, "0.16.0", '"ruff>=0.4"')

    errors = check(tmp_path)

    assert len(errors) == 1
    assert "floor" in errors[0]


def test_given_no_ruff_dependency_when_checked_then_error(tmp_path):
    _write(tmp_path, "0.16.0", '"pytest>=8"')

    errors = check(tmp_path)

    assert len(errors) == 1
    assert "no ruff dependency pin" in errors[0]


def test_given_no_precommit_config_when_checked_then_no_errors(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\ndependencies = []\n")

    assert check(tmp_path) == []


def test_given_no_ruff_hook_in_precommit_when_checked_then_no_errors(tmp_path):
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n  - repo: https://github.com/pre-commit/pre-commit-hooks\n"
        "    rev: v6.0.0\n    hooks:\n      - id: check-yaml\n"
    )
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")

    assert check(tmp_path) == []


class TestResolvedBinaryIsCompared:
    """The guard must compare the ruff that RUNS, not only the two config strings.

    TASK-0's symptom was `uv run ruff check` clean while the pre-commit hook failed
    on the same lines. Both pins can agree while the installed binary is a third
    version, and because ruff's default rule set changes across minor versions, that
    skew changes which rules the gate enforces.
    """

    def _fake_venv_ruff(self, root: Path, version: str) -> None:
        """Install a stub `.venv/bin/ruff` that reports `version`."""
        bindir = root / ".venv" / "bin"
        bindir.mkdir(parents=True)
        ruff = bindir / "ruff"
        ruff.write_text(f'#!/bin/sh\necho "ruff {version}"\n')
        ruff.chmod(0o755)

    def test_stale_venv_binary_is_reported_even_when_both_pins_agree(self, tmp_path):
        _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
        self._fake_venv_ruff(tmp_path, "0.15.5")

        errors = check(tmp_path)

        assert len(errors) == 1, errors
        assert "0.15.5" in errors[0]
        assert "actually runs" in errors[0]

    def test_matching_binary_passes(self, tmp_path):
        # The positive control for the test above: same config, agreeing binary,
        # no error. Without this, the assertion above could pass for any reason.
        _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
        self._fake_venv_ruff(tmp_path, "0.16.0")

        assert check(tmp_path) == []

    def test_absent_binary_is_not_reported_as_a_mismatch(self, tmp_path, monkeypatch):
        # A fresh clone before `uv sync` has no ruff. That is not a disagreement,
        # and reporting it as one would make the hook block every new checkout.
        monkeypatch.setattr("check_ruff_version_sync.shutil.which", lambda _: None)
        _write(tmp_path, "0.16.0", '"ruff==0.16.0"')

        assert check(tmp_path) == []

    def test_unparseable_version_output_is_not_reported_as_a_mismatch(self, tmp_path):
        _write(tmp_path, "0.16.0", '"ruff==0.16.0"')
        bindir = tmp_path / ".venv" / "bin"
        bindir.mkdir(parents=True)
        ruff = bindir / "ruff"
        ruff.write_text('#!/bin/sh\necho "something unexpected"\n')
        ruff.chmod(0o755)

        assert check(tmp_path) == []


class TestRealRepoIsInSync:
    """The actual repo must satisfy its own gate — pins AND installed binary."""

    def test_this_repo_has_no_ruff_version_drift(self):
        root = Path(__file__).resolve().parent.parent

        assert check(root) == []
