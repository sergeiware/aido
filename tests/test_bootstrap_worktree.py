"""Regression coverage for the worktree bootstrap script."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bootstrap-worktree.sh"
BASH = "/bin/bash"


def _safe_path(directory: Path) -> str:
    value = str(directory)
    if os.pathsep in value:
        raise ValueError("fixture PATH contains a separator")
    return value


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o755)


def _run_bootstrap(
    tmp_path: Path, *, lock_exists: bool
) -> tuple[subprocess.CompletedProcess[str], Path]:
    main_tree = tmp_path / "aido"
    worktree = main_tree / ".worktrees" / "feature"
    bin_dir = tmp_path / "bin"
    worktree.mkdir(parents=True)
    bin_dir.mkdir()
    (bin_dir / "bash").symlink_to(BASH)
    if lock_exists:
        (worktree / "uv.lock").touch()

    _write_executable(
        bin_dir / "git",
        f"""#!/usr/bin/env bash
set -euo pipefail
case "$2" in
  --show-toplevel) printf '%s\\n' {shlex.quote(str(worktree))} ;;
  --git-common-dir) printf '%s\\n' {shlex.quote(str(main_tree / ".git"))} ;;
esac
""",
    )
    _write_executable(
        bin_dir / "uv",
        '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "$UV_CALLS"\n',
    )
    calls = tmp_path / "uv-calls"
    environment = {"HOME": str(tmp_path), "PATH": _safe_path(bin_dir), "UV_CALLS": str(calls)}
    result = subprocess.run(
        [BASH, str(SCRIPT)],
        cwd=worktree,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, calls


def test_bootstrap_syncs_a_worktree_without_a_sibling_substrate_checkout(tmp_path):
    result, calls = _run_bootstrap(tmp_path, lock_exists=True)

    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == ["sync --frozen --extra dev"]


def test_bootstrap_handles_shell_metacharacters_in_worktree_path(tmp_path):
    result, calls = _run_bootstrap(tmp_path / "work ' and $value", lock_exists=True)
    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == ["sync --frozen --extra dev"]


def test_bootstrap_is_idempotent_and_locks_when_lock_is_absent(tmp_path):
    first, first_calls = _run_bootstrap(tmp_path, lock_exists=False)
    second = subprocess.run(
        [BASH, str(SCRIPT)],
        cwd=tmp_path / "aido" / ".worktrees" / "feature",
        env={
            "HOME": str(tmp_path),
            "PATH": _safe_path(tmp_path / "bin"),
            "UV_CALLS": str(tmp_path / "second-uv-calls"),
        },
        text=True,
        capture_output=True,
        check=False,
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first_calls.read_text().splitlines() == [
        "lock",
        "sync --frozen --extra dev",
    ]
    assert (tmp_path / "second-uv-calls").read_text().splitlines() == [
        "lock",
        "sync --frozen --extra dev",
    ]


def test_bootstrap_does_not_inherit_bash_startup_or_exported_uv(tmp_path, monkeypatch):
    startup = tmp_path / "startup"
    startup_hit = tmp_path / "startup-hit"
    function_hit = tmp_path / "function-hit"
    path_hit = tmp_path / "path-hit"
    hostile_bin = tmp_path / "hostile"
    hostile_bin.mkdir()
    _write_executable(
        hostile_bin / "bash", f"#!/bin/sh\nprintf hit > {shlex.quote(str(path_hit))}\n"
    )
    monkeypatch.setenv("PATH", _safe_path(hostile_bin))
    reloaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; print(runpy.run_path(sys.argv[1])['BASH'])",
            __file__,
        ],
        env={"HOME": str(tmp_path), "PATH": _safe_path(hostile_bin)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert reloaded.stdout.strip() == BASH
    startup.write_text(f"printf hit > {shlex.quote(str(startup_hit))}\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    function = f"() {{ printf hit > {shlex.quote(str(function_hit))}; }}"
    monkeypatch.setenv("BASH_FUNC_uv%%", function)
    control = subprocess.run(
        [BASH, "-c", "if declare -F uv >/dev/null; then uv; printf imported; fi"],
        env={
            "HOME": str(tmp_path),
            "PATH": _safe_path(hostile_bin),
            "BASH_ENV": str(startup),
            "BASH_FUNC_uv%%": function,
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert startup_hit.exists()
    if control.stdout == "imported":
        assert function_hit.exists()
    startup_hit.unlink()
    function_hit.unlink(missing_ok=True)
    result, calls = _run_bootstrap(tmp_path, lock_exists=True)
    assert result.returncode == 0, result.stderr
    assert calls.read_text().splitlines() == ["sync --frozen --extra dev"]
    assert not startup_hit.exists() and not function_hit.exists() and not path_hit.exists()


def test_bootstrap_rejects_path_separator_before_running():
    with pytest.raises(ValueError, match="separator"):
        _safe_path(Path(f"/tmp/fixture{os.pathsep}/usr/bin"))
