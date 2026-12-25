#!/usr/bin/env python3
# Managed by project-template: formatting is off so every consumer holds the same bytes.
# fmt: off
"""Fail if pyproject.toml's ruff pin and .pre-commit-config.yaml's ruff rev
disagree (SW ruff-unification sweep, 2026-07-27).

The pre-commit hook (ruff-pre-commit) and a developer's `uv run ruff` are two
separate binaries provisioned from two separate pins. Nothing keeps them in
sync by default, so a repo can be green in the pre-commit gate and red at the
terminal (or vice versa) with no warning. This script is wired in as a local
pre-commit hook so the disagreement is caught at commit time, not discovered
months later by a confused agent.

A floor (`ruff>=X`) in pyproject.toml is also treated as a failure even if the
resolved lockfile version happens to match today: a floor lets `uv lock
--upgrade` (or a fresh clone with no lockfile) silently drift past the
pre-commit pin. Only an exact `ruff==X.Y.Z` pin is accepted.

TASK-0: comparing the two *config strings* was never sufficient. Both can agree
while the ruff binary that actually runs is a third version — a stale `.venv` that
was never re-synced after the pin moved, or a `ruff` earlier on PATH. That is
exactly the failure TASK-0 reported: `uv run ruff check` was clean while the
pre-commit hook failed on the same lines. So this also resolves the ACTUAL
`ruff --version` from the uv-managed venv and compares it to the pin. This
matters because ruff's DEFAULT RULE SET changes across minor versions (0.16.0
broadened it from ~4 rule families to ~414), so a version skew silently changes
what the gate enforces, not merely how it reports.
"""

from __future__ import annotations

import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

PRECOMMIT_REV_RE = re.compile(
    r"repo:\s*https://github\.com/astral-sh/ruff-pre-commit\s*\n\s*rev:\s*v([0-9][0-9A-Za-z.]*)"
)
PYPROJECT_PIN_RE = re.compile(r'"ruff==([0-9][0-9A-Za-z.]*)"')
PYPROJECT_FLOOR_RE = re.compile(r'"ruff(>=|>|~=|<=|<|!=)[0-9]')
RUFF_VERSION_RE = re.compile(r"^ruff\s+([0-9][0-9A-Za-z.]*)")
RUFF_VERSION_RETRY_DELAY_SECONDS = 0.5
_UNSET = "<unset>"


def resolved_ruff_version(root: Path) -> str | None:
    """Return the version of the ruff binary that would actually run, or None.

    Prefers the uv-managed venv's own ruff (``.venv/bin/ruff``) because that is
    what ``uv run ruff`` invokes. Returns None when no ruff can be found or it
    cannot be executed — an *absent* binary is not a version disagreement, and
    must not be reported as one (a fresh clone before `uv sync` is not broken).
    """
    candidates = [root / ".venv" / "bin" / "ruff", root / ".venv" / "Scripts" / "ruff.exe"]
    binary = next((c for c in candidates if c.exists()), None)
    if binary is None:
        found = shutil.which("ruff")
        if found is None:
            return None
        binary = Path(found)
    try:
        out = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    match = RUFF_VERSION_RE.match(out.stdout.strip())
    return match.group(1) if match else None

TABLE_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
TABLE_KEY_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*=")
SYNC_FLAG_BY_TABLE = {
    "project.optional-dependencies": "--extra",
    "dependency-groups": "--group",
}


def _sync_command(pyproject_text: str) -> str:
    table = key = None
    for line in pyproject_text.splitlines():
        header = TABLE_HEADER_RE.match(line)
        if header:
            table, key = header.group(1).strip(), None
            continue
        entry = TABLE_KEY_RE.match(line)
        if entry:
            key = entry.group(1)
        if PYPROJECT_PIN_RE.search(line) and key and table in SYNC_FLAG_BY_TABLE:
            return f"uv sync {SYNC_FLAG_BY_TABLE[table]} {key}"
    return "uv sync"


def sync(root: Path) -> int:
    """Align the exact pin with the rendered hook and refresh an existing lock.

    The manifest records the target even if UV is interrupted. Re-running sync
    checks the lock against that manifest and can finish the refresh.
    """
    precommit_path = root / ".pre-commit-config.yaml"
    pyproject_path = root / "pyproject.toml"
    if not precommit_path.is_file() or not pyproject_path.is_file():
        return 0

    rev = PRECOMMIT_REV_RE.search(precommit_path.read_text(encoding="utf-8"))
    manifest = pyproject_path.read_bytes().decode("utf-8")
    if rev is None or PYPROJECT_PIN_RE.search(manifest) is None:
        return 0

    updated = PYPROJECT_PIN_RE.sub(f'"ruff=={rev.group(1)}"', manifest)
    if updated != manifest:
        target = pyproject_path.resolve()
        pending: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, delete=False
            ) as temporary:
                pending = Path(temporary.name)
                temporary.write(updated.encode("utf-8"))
            pending.chmod(stat.S_IMODE(target.stat().st_mode))
            pending.replace(target)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    uv = shutil.which("uv")
    if uv is None or not (root / "uv.lock").is_file():
        return 0
    if updated == manifest and subprocess.run(
        [uv, "lock", "--check"], cwd=root, capture_output=True, check=False
    ).returncode == 0:
        return 0
    result = subprocess.run(
        [uv, "lock", "--upgrade-package", "ruff"], cwd=root, check=False
    )
    if result.returncode:
        print(
            "ruff-version-sync: lock refresh failed. Run `uv lock --upgrade-package ruff` to retry.",
            file=sys.stderr,
        )
    return result.returncode


def check(root: Path) -> list[str]:
    """Return a list of error messages; empty means everything is in sync."""
    precommit_path = root / ".pre-commit-config.yaml"
    pyproject_path = root / "pyproject.toml"

    if not precommit_path.exists() or not pyproject_path.exists():
        return []

    precommit_text = precommit_path.read_text()
    pyproject_text = pyproject_path.read_text()

    if "astral-sh/ruff-pre-commit" not in precommit_text:
        return []  # non-python tech stack, or ruff hook not present here

    errors: list[str] = []

    precommit_rev = PRECOMMIT_REV_RE.search(precommit_text)
    if precommit_rev is None:
        errors.append(
            "ruff-version-sync: could not parse the ruff-pre-commit rev out of "
            ".pre-commit-config.yaml"
        )
        return errors

    pyproject_pin = PYPROJECT_PIN_RE.search(pyproject_text)
    if pyproject_pin is None:
        if PYPROJECT_FLOOR_RE.search(pyproject_text):
            errors.append(
                "ruff-version-sync: pyproject.toml pins ruff with a floor "
                "(e.g. ruff>=X) instead of an exact ruff==X.Y.Z pin -- a floor "
                "lets `uv lock --upgrade` drift away from the pre-commit rev "
                f"(currently v{precommit_rev.group(1)})"
            )
        else:
            errors.append(
                "ruff-version-sync: pyproject.toml has no ruff dependency pin "
                f"to compare against the pre-commit rev (v{precommit_rev.group(1)})"
            )
        return errors

    if precommit_rev.group(1) != pyproject_pin.group(1):
        errors.append(
            f"ruff-version-sync: pre-commit pins ruff {precommit_rev.group(1)} "
            f"but pyproject.toml pins ruff {pyproject_pin.group(1)} -- these "
            "must be identical (the pre-commit hook and `uv run ruff` are "
            "different binaries; a mismatch means green-in-gate can be "
            "red-in-terminal, or vice versa)."
        )

    # The two config strings agreeing does not mean the ruff that RUNS agrees
    # (TASK-0/TASK-0). A stale .venv, or a ruff earlier on PATH, is a third
    # version — and since ruff's default rule set changes across minor versions,
    # a skew silently changes what the gate enforces.
    resolved = resolved_ruff_version(root)
    if resolved is not None and resolved != pyproject_pin.group(1):
        # A concurrent `uv sync` can transiently replace the shared venv's
        # binary while this hook is running. Retry exactly once before treating
        # a version-string mismatch as stale; absent/unexecutable binaries
        # remain non-errors as above.
        time.sleep(RUFF_VERSION_RETRY_DELAY_SECONDS)
        retried_resolved = resolved_ruff_version(root)
        if retried_resolved == pyproject_pin.group(1):
            return errors
        errors.append(
            f"ruff-version-sync: pyproject.toml pins ruff {pyproject_pin.group(1)} "
            f"but the ruff binary that actually runs reports {resolved} -- the "
            "environment is stale. Run `uv sync --extra dev` to re-provision it. "
            "(ruff's default rule set changes across minor versions, so a skew "
            "changes which rules the gate enforces, not just the version string.)"
        )

    return errors


def _main_worktree(root: Path) -> Path | None:
    """Return the main working tree's root when `root` is a linked worktree."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    common = Path(out.stdout.strip())
    if not common.is_absolute():
        common = (root / common).resolve()
    return common.parent


def _venv_ruff(root: Path) -> Path | None:
    """Locate the project venv's ruff executable without consulting PATH."""
    exe = "ruff" + (sysconfig.get_config_var("EXE") or "")
    executable_names = [exe]
    if sys.platform == "win32":
        executable_names.append("ruff.cmd")
    roots = [root]
    main_tree = _main_worktree(root)
    if main_tree is not None and main_tree != root:
        roots.append(main_tree)

    candidates = [
        r / ".venv" / sub / name
        for r in roots
        for sub in ("bin", "Scripts")
        for name in executable_names
    ]
    candidates.extend(
        Path(sysconfig.get_path("scripts")) / name for name in executable_names
    )

    return next((c for c in candidates if c.is_file()), None)


def _installed_ruff_version(root: Path) -> str | None:
    ruff = _venv_ruff(root)
    if ruff is None:
        return None
    try:
        out = subprocess.run(
            [str(ruff), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    match = re.search(r"([0-9][0-9A-Za-z.]*)", out.stdout)
    return match.group(1) if match else None


def check_installed_version(root: Path, installed: str | None = _UNSET) -> list[str]:
    """Return errors if the installed ruff disagrees with pyproject.toml's pin."""
    pyproject_path = root / "pyproject.toml"
    if not pyproject_path.exists():
        return []

    pyproject_text = pyproject_path.read_text()
    pyproject_pin = PYPROJECT_PIN_RE.search(pyproject_text)
    if pyproject_pin is None:
        return []

    pin = pyproject_pin.group(1)
    command = _sync_command(pyproject_text)
    if installed is _UNSET:
        installed = _installed_ruff_version(root)

    if installed is None:
        return [
            (
                f"ruff-version-sync: pyproject.toml pins ruff {pin} but ruff is "
                f"not installed in the project environment -- run `{command}`. "
                "Until then `ruff check` resolves to some other binary (or none), "
                "so the hard gate's verdict says nothing about this repo."
            )
        ]

    if installed != pin:
        return [
            (
                f"ruff-version-sync: pyproject.toml pins ruff {pin} but the "
                f"project environment has ruff {installed} installed -- run "
                f"`{command}`. A stale venv makes the documented hard gate "
                "report a different verdict than the pinned pre-commit hook, so "
                "a green gate proves nothing about whether the commit survives."
            )
        ]

    return []



def main() -> int:
    root = Path.cwd()
    if sys.argv[1:] == ["--sync"]:
        return sync(root)
    errors = check(root) + check_installed_version(root)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
