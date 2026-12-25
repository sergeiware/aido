"""The `uv-lock-revision` pre-commit hook holds uv.lock to the recorded revision."""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_uv_lock_revision.py"
LOCK_HEAD = 'version = 1\nrevision = {revision}\nrequires-python = ">=3.11.5"\n'


def _recorded_revision() -> int:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return int(pyproject["tool"]["ai-fleet"]["uv-lock-revision"])


def _hook(*locks: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, locks)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_given_the_committed_lock_when_hooked_then_it_passes() -> None:
    result = _hook(REPO_ROOT / "uv.lock")

    assert result.returncode == 0, result.stderr
    assert _recorded_revision() == 5


def test_given_a_revision_3_lock_when_hooked_then_it_refuses_with_the_fix(tmp_path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text(LOCK_HEAD.format(revision=3), encoding="utf-8")

    result = _hook(lock)

    assert result.returncode == 1
    assert "`revision = 3`" in result.stderr
    assert "uv-lock-revision = 5" in result.stderr
    assert ">=0.13.8" in result.stderr


def test_given_a_lock_with_no_revision_line_when_hooked_then_it_refuses(tmp_path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text('version = 1\nrequires-python = ">=3.11.5"\n', encoding="utf-8")

    result = _hook(lock)

    assert result.returncode == 1
    assert "no `revision =` line" in result.stderr


def test_given_one_good_and_one_stale_lock_when_hooked_then_only_the_stale_one_is_named(
    tmp_path,
) -> None:
    good = tmp_path / "good" / "uv.lock"
    stale = tmp_path / "stale" / "uv.lock"
    for lock, revision in ((good, 5), (stale, 3)):
        lock.parent.mkdir()
        lock.write_text(LOCK_HEAD.format(revision=revision), encoding="utf-8")

    result = _hook(good, stale)

    assert result.returncode == 1
    assert str(stale) in result.stderr
    assert str(good) not in result.stderr


def test_given_the_precommit_config_when_read_then_the_hook_runs_on_every_staged_uv_lock() -> None:
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    if "uv-lock-revision" not in hooks:
        pytest.skip("public .pre-commit-config.yaml carries only the public visibility gate")

    hook = hooks["uv-lock-revision"]

    assert hook["entry"] == "python3 scripts/check_uv_lock_revision.py"
    assert hook.get("pass_filenames", True) is True
    assert hook.get("stages", ["pre-commit"]) == ["pre-commit"]
    assert re.search(hook["files"], "uv.lock")
    assert re.search(hook["files"], "packages/ai-mail/uv.lock")
    assert not re.search(hook["files"], "uv.lock.bak")


def test_given_every_workflow_when_read_then_each_uv_install_is_the_floor_that_writes_it() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    floor = pyproject["tool"]["uv"]["required-version"].removeprefix(">=")
    workflows = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))

    pins = {
        (workflow.name, version)
        for workflow in workflows
        for version in re.findall(
            r"https://astral\.sh/uv/([^/]+)/install\.sh", workflow.read_text(encoding="utf-8")
        )
    }

    assert {name for name, _ in pins} >= {"ci.yml", "pr-check.yml"}
    assert {version for _, version in pins} == {floor}
