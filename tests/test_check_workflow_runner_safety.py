"""Exercise the runner safety gate through its command-line entry point."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_workflow_runner_safety.py"
VISIBILITY_RUNNER = (
    "${{ fromJSON(github.event.repository.private && "
    '\'["self-hosted","linux","x64","example-runner"]\' || \'["ubuntu-latest"]\') }}'
)


def run_check(directory):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(directory)],
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    ("trigger", "runner", "safe"),
    [
        ("pull_request", "[self-hosted, linux]", False),
        ("pull_request_target", "self-hosted", False),
        ("workflow_dispatch", "self-hosted", True),
        ("pull_request", VISIBILITY_RUNNER, True),
        ("pull_request_target", VISIBILITY_RUNNER, True),
        ("pull_request", "ubuntu-latest", True),
        ("[push, pull_request]", "self-hosted", False),
        ("{pull_request: {branches: [main]}}", "self-hosted", False),
        (
            "pull_request",
            (
                "${{ github.event.pull_request.head.repo.full_name == github.repository "
                "&& 'self-hosted' || 'ubuntu-latest' }}"
            ),
            True,
        ),
        (
            "pull_request_target",
            (
                "${{ github.event.pull_request.head.repo.full_name == "
                "github.event.pull_request.base.repo.full_name "
                "&& 'self-hosted' || 'ubuntu-latest' }}"
            ),
            True,
        ),
        ("pull_request", "${{ matrix.runner }}", False),
        ("pull_request", "{group: workstation}", False),
        ("pull_request", "example-runner", False),
        ("pull_request", VISIBILITY_RUNNER.replace("private &&", "private == true &&"), True),
        ("pull_request", VISIBILITY_RUNNER.replace("private &&", "private == false &&"), False),
        ("pull_request", VISIBILITY_RUNNER.replace("ubuntu-latest", "self-hosted"), False),
        (
            "pull_request",
            VISIBILITY_RUNNER.replace("private &&", "private || true &&"),
            False,
        ),
    ],
)
def test_runner_safety(tmp_path, trigger, runner, safe):
    (tmp_path / "fixture.yml").write_text(
        f"on: {trigger}\njobs:\n  build:\n    runs-on: {runner}\n"
    )
    result = run_check(tmp_path)
    assert result.returncode == (0 if safe else 1), result.stderr
    if not safe:
        assert "fixture.yml: job build:" in result.stderr
        assert "self-hosted" in result.stderr


def test_malformed_yaml_fails_without_traceback(tmp_path):
    (tmp_path / "broken.yaml").write_text("on: [pull_request\njobs: {}\n")
    result = run_check(tmp_path)
    assert result.returncode == 1
    assert "broken.yaml: invalid YAML" in result.stderr
    assert "Traceback" not in result.stderr


def test_all_workflows_are_checked(tmp_path):
    (tmp_path / "safe.yml").write_text("on: workflow_dispatch\njobs: {}\n")
    (tmp_path / "unsafe.yaml").write_text(
        "on: pull_request\njobs:\n  outsider:\n    runs-on: self-hosted\n"
    )
    result = run_check(tmp_path)
    assert result.returncode == 1
    assert "unsafe.yaml: job outsider:" in result.stderr


def test_repository_workflows_pass():
    result = run_check(ROOT / ".github/workflows")
    assert result.returncode == 0, result.stderr


def test_real_ci_is_safe_if_pr_trigger_is_added(tmp_path):
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "  workflow_dispatch:" in workflow
    (tmp_path / "ci.yml").write_text(workflow.replace("  workflow_dispatch:", "  pull_request:"))
    result = run_check(tmp_path)
    assert result.returncode == 0, result.stderr
