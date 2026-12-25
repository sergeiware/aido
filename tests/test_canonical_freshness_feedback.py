"""T-06R feedback, fallback-notice, and advisory-hook regression coverage."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import pytest

from aido.canonical_resources import (
    CanonicalResourceError,
    ResolvedCanonical,
    canonical_resource_invocation,
    resolve_canonical,
)
from aido.canonical_vendor import (
    FRESHNESS_EXIT_DRIFT,
    FRESHNESS_EXIT_ERROR,
    FRESHNESS_EXIT_FRESH,
    CanonicalVendorError,
)
from aido.cli import _cmd_canonical_vendor

RESOURCE = "procedures/task-authoring-standards.md"
HOOK = Path(__file__).parents[1] / ".githooks" / "canonical-vendor-freshness.sh"
SYNC_WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "canonical-sync.yml"


@pytest.fixture
def package_fallback(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled.md"
    bundled.write_text("bundled canonical\n", encoding="utf-8")
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda relpath: ResolvedCanonical(bundled, "package", relpath),
    )
    monkeypatch.setattr(
        "aido.canonical_resources.load_ai_harness_source",
        lambda _start: type("Source", (), {"explicit": False, "repository": tmp_path / "absent"})(),
    )
    return tmp_path


def test_package_fallback_notice_is_once_per_explicit_invocation(package_fallback, monkeypatch):
    events = []
    monkeypatch.setattr(
        "aido.canonical_resources.log.info", lambda *args, **kwargs: events.append((args, kwargs))
    )

    with canonical_resource_invocation():
        resolve_canonical(RESOURCE, start=package_fallback)
        resolve_canonical(RESOURCE, start=package_fallback)

    assert len(events) == 1
    assert events[0][0] == ("canonical_resource_package_fallback",)
    assert events[0][1]["resource_source"] == "package"
    assert events[0][1]["packaged_upstream_oid"]
    assert events[0][1]["packaged_upstream_revision"]


def test_package_fallback_notice_does_not_leak_between_library_invocations(
    package_fallback, monkeypatch
):
    events = []
    monkeypatch.setattr(
        "aido.canonical_resources.log.info", lambda *args, **kwargs: events.append((args, kwargs))
    )

    with canonical_resource_invocation():
        resolve_canonical(RESOURCE, start=package_fallback)
    with canonical_resource_invocation():
        resolve_canonical(RESOURCE, start=package_fallback)

    assert len(events) == 2


def test_integrity_error_is_diagnosed_after_fallback_notice(package_fallback, monkeypatch):
    events = []
    diagnostics = []
    monkeypatch.setattr(
        "aido.canonical_resources.log.info", lambda *args, **kwargs: events.append((args, kwargs))
    )
    monkeypatch.setattr(
        "aido.canonical_resources.log.error",
        lambda *args, **kwargs: diagnostics.append((args, kwargs)),
    )

    with canonical_resource_invocation():
        resolve_canonical(RESOURCE, start=package_fallback)
        monkeypatch.setattr(
            "aido.canonical_resources._package_resource",
            lambda _relpath: (_ for _ in ()).throw(
                CanonicalResourceError("mandatory bundled canonical resource is unavailable")
            ),
        )
        with pytest.raises(CanonicalResourceError, match="mandatory bundled"):
            resolve_canonical(RESOURCE, start=package_fallback)

    assert len(events) == 1
    assert diagnostics == [
        (
            ("canonical_resource_error",),
            {"msg": "mandatory bundled canonical resource is unavailable"},
        )
    ]


def test_advisory_hook_clearly_skips_unavailable_source(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        'echo "release source repository is unavailable: /missing" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    result = subprocess.run(
        ["bash", str(HOOK)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"},
    )

    assert result.returncode == 0
    assert "SKIP: local ai-harness source is unavailable" in result.stdout
    assert "Fresh:" not in result.stdout


def test_advisory_hook_uses_current_worktree_project_for_freshness(tmp_path):
    main_checkout = tmp_path / "main"
    worktree = tmp_path / "worktree"
    main_checkout.mkdir()
    worktree.mkdir()
    for checkout, marker in ((main_checkout, "main"), (worktree, "worktree")):
        subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
        lock_path = checkout / "src" / "aido" / "_bundled_docs" / "canonical-vendor-lock.json"
        lock_path.parent.mkdir(parents=True)
        lock_path.write_text(f'{{"checkout": "{marker}"}}\n', encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        "set -eu\n"
        'test "$1" = "run"\n'
        'test "$2" = "--group"\n'
        'test "$3" = "fleet"\n'
        'test "$4" = "--project"\n'
        f'test "$5" = "{worktree}"\n'
        'test "$6" = "aido"\n'
        'test "$7" = "canonical-vendor"\n'
        'test "$8" = "freshness"\n'
        'grep -q \'"checkout": "worktree"\' "$5/src/aido/_bundled_docs/canonical-vendor-lock.json"\n',
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    result = subprocess.run(
        ["bash", str(HOOK)],
        cwd=worktree,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"},
    )

    assert result.returncode == 0
    assert result.stdout == (
        "[canonical-vendor] Fresh: bundled canonical resources match the configured source.\n"
    )


@pytest.mark.parametrize(
    "freshness_result, expected",
    [
        (False, FRESHNESS_EXIT_FRESH),
        (True, FRESHNESS_EXIT_DRIFT),
        (CanonicalVendorError("broken lock"), FRESHNESS_EXIT_ERROR),
    ],
)
def test_freshness_cli_uses_distinct_fresh_drift_and_error_exit_codes(
    monkeypatch, freshness_result, expected
):
    if isinstance(freshness_result, Exception):
        monkeypatch.setattr(
            "aido.canonical_vendor.freshness",
            lambda **_kwargs: (_ for _ in ()).throw(freshness_result),
        )
    else:
        monkeypatch.setattr("aido.canonical_vendor.freshness", lambda **_kwargs: freshness_result)

    args = argparse.Namespace(canonical_vendor_command="freshness", ref=None)
    assert _cmd_canonical_vendor(args) == expected


def test_sync_workflow_updates_only_after_verified_drift_and_accepts_upstream_dispatch():
    workflow = SYNC_WORKFLOW.read_text(encoding="utf-8")

    assert "repository_dispatch:" in workflow
    assert "types: [canonical-docs-changed]" in workflow
    assert "github.event.client_payload.canonical_paths_changed == true" in workflow
    assert 'case "$status" in' in workflow
    assert "1)\n              # Update preserves" in workflow
    assert "aido canonical-vendor update" in workflow
    assert (
        '2)\n              echo "Canonical freshness verification failed; refusing to update."'
        in workflow
    )
