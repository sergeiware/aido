#!/usr/bin/env python3
"""Refuse a uv.lock whose `revision =` line differs from the recorded one.

uv writes its own lock revision on any relock that changes content: 0.12.5 writes 3,
0.13.8 writes 5, and 0.13.8 cannot write 3. A host on another uv therefore flips the
line on its next real relock. pyproject.toml records the revision this repository
commits as `[tool.ai-fleet] uv-lock-revision`, beside the `[tool.uv] required-version`
floor that writes it; this pre-commit hook holds every staged uv.lock to that revision.

Usage: check_uv_lock_revision.py LOCK ...
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
REVISION_LINE = re.compile(r"^revision\s*=\s*(\d+)\s*$", re.MULTILINE)


def recorded(pyproject: Path) -> tuple[int, str]:
    """The lock revision pyproject.toml records and the uv floor that writes it."""
    tool = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]
    return int(tool["ai-fleet"]["uv-lock-revision"]), str(tool["uv"]["required-version"])


def problem(lock: Path, revision: int, floor: str) -> str | None:
    """Why this lock is refused, or None when its revision matches the record."""
    found = REVISION_LINE.search(lock.read_text(encoding="utf-8"))
    fix = (
        f"Fix: set that line to `revision = {revision}` and confirm with `uv lock --check` "
        f"under uv {floor} (pyproject.toml [tool.uv] required-version). A relock that "
        "changes nothing keeps the old line; one that changes content writes the "
        "running uv's own revision."
    )
    if found is None:
        return f"{lock}: no `revision =` line, but pyproject.toml records {revision}. {fix}"
    if int(found.group(1)) == revision:
        return None
    return (
        f"{lock}: `revision = {found.group(1)}`, but pyproject.toml records "
        f"`[tool.ai-fleet] uv-lock-revision = {revision}`. {fix}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("locks", nargs="*", type=Path)
    args = parser.parse_args(argv)
    revision, floor = recorded(PYPROJECT)
    problems = [
        message for lock in args.locks if (message := problem(lock, revision, floor)) is not None
    ]
    for message in problems:
        print(message, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
