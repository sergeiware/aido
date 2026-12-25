"""Classification gate for tracked shell, JS, and TS test scripts in aido."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_NON_PYTHON_TEST_RE = re.compile(
    r"(?:^|/)(?:(?:test|smoke)[^/]*|[^/]+\.(?:test|spec))\.(?:sh|m?js|cjs|tsx?)$"
)
_EXCLUDED_PREFIXES = ("tests/fixtures/", "node_modules/")

ADOPTED: dict[str, tuple[str, ...]] = {}

MANUAL_BY_DESIGN: dict[str, tuple[str, str]] = {
    "scripts/smoke-test-draft.sh": (
        "Manual E2E smoke validation",
        "Invokes live `aido draft research --smoke` CLI end-to-end against an installed aido binary.",
    ),
}


def _tracked_non_python_test_files() -> set[str]:
    ls = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if ls.returncode == 0 and ls.stdout:
        candidates = [p for p in ls.stdout.split("\0") if p]
    else:
        candidates = [
            p.relative_to(ROOT).as_posix()
            for p in ROOT.rglob("*")
            if p.is_file() and ".git" not in p.parts
        ]
    found: set[str] = set()
    for rel in candidates:
        if rel.startswith(_EXCLUDED_PREFIXES):
            continue
        if _NON_PYTHON_TEST_RE.search(rel):
            found.add(rel)
    return found


def test_no_duplicate_non_python_suite_classification() -> None:
    overlap = set(ADOPTED) & set(MANUAL_BY_DESIGN)
    assert not overlap, f"In both ADOPTED and MANUAL_BY_DESIGN: {sorted(overlap)}"


def test_every_tracked_non_python_test_file_is_classified() -> None:
    on_disk = _tracked_non_python_test_files()
    registered = set(ADOPTED) | set(MANUAL_BY_DESIGN)
    unclassified = sorted(on_disk - registered)
    stale = sorted(registered - on_disk)
    assert not unclassified, (
        "Runnerless shell/JS/TS test files must be gated in ADOPTED or declared in "
        f"MANUAL_BY_DESIGN: {unclassified}"
    )
    assert not stale, f"Classified non-Python test entries missing from repo: {stale}"


@pytest.mark.parametrize("rel_path", sorted(MANUAL_BY_DESIGN))
def test_manual_by_design_scripts_declare_reason_and_parse(rel_path: str) -> None:
    marker, reason = MANUAL_BY_DESIGN[rel_path]
    assert reason.strip(), f"Empty manual-only reason for {rel_path}"
    target = ROOT / rel_path
    text = target.read_text(encoding="utf-8")
    assert marker in text, (
        f"{rel_path} is classified MANUAL_BY_DESIGN but lacks {marker!r} in its source"
    )
    if target.suffix == ".sh":
        syntax = subprocess.run(
            ["bash", "-n", str(target)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert syntax.returncode == 0, f"bash -n failed for {rel_path}:\n{syntax.stderr}"
