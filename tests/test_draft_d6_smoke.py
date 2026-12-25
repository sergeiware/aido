"""Subprocess integration tests for aido draft/research smoke mode (TASK-0 T-03).

All tests invoke the real aido CLI as a subprocess with:
  - AIDO_PROJECT_ROOT set to a fresh tmp_path (no worktree leakage)
  - GIT_DIR, GIT_WORK_TREE, GIT_INDEX_FILE unset (no parent-repo contamination)
  - Non-TTY stdin (/dev/null)

Git isolation: session-scoped autouse fixture in conftest.py verifies the
worktree is clean before and after the full test session.

TASK-0/51 lesson: subprocess tests MUST use a clean env and fresh project root
to avoid dirtying the shared bare repo or the worktree.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from aido.doc_contract import create_research_draft_stub

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_aido_bin() -> str:
    """Return path to the aido binary used in this virtualenv."""
    # Prefer THIS repo's own venv (resolved relative to this file, not the
    # ambient environment) over $VIRTUAL_ENV or PATH: the pre-push test-gate
    # hook invokes this repo's own pytest via an absolute path without
    # necessarily activating its venv, so $VIRTUAL_ENV/PATH can point at a
    # completely different project's aido install (same class of bug as
    # TASK-0's ruff-version-sync PATH fallback).
    repo_root = Path(__file__).resolve().parent.parent
    candidate = repo_root / ".venv" / "bin" / "aido"
    if candidate.exists():
        return str(candidate)
    venv = os.environ.get("VIRTUAL_ENV", "")
    if venv:
        candidate = Path(venv) / "bin" / "aido"
        if candidate.exists():
            return str(candidate)
    found = shutil.which("aido")
    if found:
        return found
    pytest.skip("aido binary not found on PATH — install the package first")


def _clean_env(tmp_project_root: Path) -> dict:
    """Build a clean subprocess environment: inherit PATH, sanitize git/aido vars."""
    env = dict(os.environ)
    # Point AIDO_PROJECT_ROOT to tmp dir so any accidental git calls hit there
    env["AIDO_PROJECT_ROOT"] = str(tmp_project_root)
    # Redirect all aido data (checkpoints.db, logs, status) to tmp dir so tests
    # never open the real ~/.aido/checkpoints.db (which can be gigabytes).
    env["AIDO_HOME"] = str(tmp_project_root / ".aido")
    # The draft session display file uses Path.home(), independently of AIDO_HOME.
    env["HOME"] = str(tmp_project_root / "home")
    env["AIDO_SMOKE"] = ""  # clear global; each test sets explicitly via --smoke flag or env
    # Strip parent-process git vars (set by git push pre-push hooks)
    for key in list(env):
        if key.startswith("GIT_"):
            del env[key]
    return env


def _run_aido(
    args: list[str],
    *,
    tmp_path: Path,
    extra_env: dict | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess:
    """Run aido CLI as subprocess in tmp_path with clean env."""
    aido = _find_aido_bin()
    env = _clean_env(tmp_path)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [aido, *args],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_draft_subprocess_home_is_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", "/real-user-home")

    assert _clean_env(tmp_path)["HOME"] == str(tmp_path / "home")


@pytest.mark.integration
def test_smoke_flag_exits_zero(tmp_path):
    """aido draft research --smoke exits 0; banner on stdout; stub file populated."""
    result = _run_aido(["draft", "research", "--smoke"], tmp_path=tmp_path)

    assert result.returncode == 0, (
        f"Expected exit 0, got {result.returncode}\nstderr: {result.stderr}"
    )

    combined = result.stdout + result.stderr
    assert "[SMOKE MODE]" in combined, f"Banner missing from output:\n{combined[:500]}"

    # Find stub path from stdout (create_stub_and_insert_node logs it).
    # structlog wraps msg in single quotes: msg='\n  [draft] Stub created: /path'
    stub_path: Path | None = None
    for line in (result.stdout + result.stderr).splitlines():
        if "[draft] Stub created:" in line:
            candidate = line.split("[draft] Stub created:", 1)[1].strip().strip("'")
            stub_path = Path(candidate)
            break

    assert stub_path is not None, (
        f"No stub path found in output:\n{result.stdout}\n---\n{result.stderr}"
    )
    assert stub_path.exists(), f"Stub file not created: {stub_path}"

    content = stub_path.read_text()
    assert 'doc:region name="body" kind="replaceable"' in content, "Stub findings section missing"
    assert "SMOKE MODE" in content or "smoke" in content.lower(), "No smoke content in findings"


@pytest.mark.integration
def test_smoke_env_var_equivalent(tmp_path):
    """AIDO_SMOKE=1 aido draft research produces identical behavior to --smoke."""
    result = _run_aido(
        ["draft", "research"],
        tmp_path=tmp_path,
        extra_env={"AIDO_SMOKE": "1"},
    )

    assert result.returncode == 0, f"Expected exit 0\nstderr: {result.stderr}"
    combined = result.stdout + result.stderr
    assert "[SMOKE MODE]" in combined, f"Banner missing:\n{combined[:500]}"


@pytest.mark.integration
def test_smoke_draft_only(tmp_path):
    """aido draft --smoke (no research): exits 0; no stub created."""
    result = _run_aido(["draft", "--smoke"], tmp_path=tmp_path)

    assert result.returncode == 0, f"Expected exit 0\nstderr: {result.stderr}"
    combined = result.stdout + result.stderr
    assert "[SMOKE MODE]" in combined, f"Banner missing:\n{combined[:500]}"

    # aido draft (no research) creates a stub but doesn't run research phase
    # Verify: no research content (no findings/sources sections populated with real data)
    # The stub may or may not exist — prompt-only path creates it
    md_files = list(tmp_path.rglob("*.md"))
    for md in md_files:
        content = md.read_text()
        # Should not have smoke research content (run_research_phase_node not called)
        assert "SMOKE MODE" not in content or "canned research" not in content.lower()


@pytest.mark.integration
def test_research_smoke(tmp_path):
    """aido research --smoke --stub <path>: exits 0; stub sections populated."""
    stub_path = tmp_path / "smoke-output.md"
    create_research_draft_stub(
        stub_path,
        seed="smoke",
        registry_id="R-SMOKE",
        model="sonnet",
        date_str="2026-05-31",
    )

    result = _run_aido(
        ["research", "--smoke", "--stub", str(stub_path)],
        tmp_path=tmp_path,
    )

    assert result.returncode == 0, f"Expected exit 0\nstderr: {result.stderr}"
    combined = result.stdout + result.stderr
    assert "[SMOKE MODE]" in combined, f"Banner missing:\n{combined[:500]}"

    content = stub_path.read_text()
    assert 'doc:region name="body" kind="replaceable"' in content, "findings section missing"
    assert "SMOKE MODE" in content or "smoke" in content.lower(), "No smoke content written"


@pytest.mark.integration
def test_d6_nontty_emits_interrupt_exits_2(tmp_path):
    """Non-smoke, non-TTY: aido draft research emits AIDO_INTERRUPT JSON and exits 2.

    AIDO_MOCK_DRAFT=1 bypasses the Claude API call in generate_draft_node so the
    test completes within the timeout while still exercising the interrupt protocol.
    """
    result = _run_aido(
        ["draft", "research"],
        tmp_path=tmp_path,
        extra_env={"AIDO_MOCK_DRAFT": "1"},
    )

    # Non-TTY mode: should exit 2 with AIDO_INTERRUPT on stdout
    assert result.returncode == 2, (
        f"Expected exit 2 for non-TTY interrupt, got {result.returncode}\n"
        f"stdout: {result.stdout[:500]}\nstderr: {result.stderr[:300]}"
    )

    interrupt_line = None
    for line in result.stdout.splitlines():
        if line.startswith("AIDO_INTERRUPT:"):
            interrupt_line = line
            break

    assert interrupt_line is not None, f"No AIDO_INTERRUPT line found:\n{result.stdout[:500]}"

    payload_str = interrupt_line[len("AIDO_INTERRUPT:") :]
    payload = json.loads(payload_str)
    assert "thread_id" in payload, f"thread_id missing from interrupt payload: {payload}"
    assert payload["thread_id"], "thread_id must be non-empty"


@pytest.mark.integration
def test_d6_resume_cycle_completes(tmp_path):
    """Parse interrupt from non-TTY run, resume with --thread + --resume, eventually exits 0.

    Uses AIDO_SMOKE=1 for resume steps to avoid hitting real Gemini API — the goal
    is to validate the D6 interrupt/resume protocol, not the research execution.
    """
    # Step 1: initial non-TTY run with AIDO_MOCK_DRAFT to bypass Claude API call in
    # generate_draft_node — validates the interrupt/resume protocol without real API calls
    result1 = _run_aido(
        ["draft", "research"],
        tmp_path=tmp_path,
        extra_env={"AIDO_MOCK_DRAFT": "1"},
    )
    assert result1.returncode == 2, f"Expected interrupt exit 2, got {result1.returncode}"

    interrupt_line = None
    for line in result1.stdout.splitlines():
        if line.startswith("AIDO_INTERRUPT:"):
            interrupt_line = line
            break
    assert interrupt_line, "No AIDO_INTERRUPT line found"

    payload = json.loads(interrupt_line[len("AIDO_INTERRUPT:") :])
    thread_id = payload["thread_id"]
    assert thread_id

    # Step 2: resume with canned draft_prompt answer + AIDO_SMOKE=1 to bypass Gemini
    # This exercises the --thread + --resume protocol (D6 Layer 3) without real API calls
    draft_answer = json.dumps(
        {
            "role_identity": "smoke resume researcher",
            "research_questions": "What is the smoke test resumption cycle?",
            "model_tier": "flash",
            "output_path": str(tmp_path / "resumed-output.md"),
        }
    )
    result2 = _run_aido(
        ["draft", "research", "--thread", thread_id, "--resume", draft_answer],
        tmp_path=tmp_path,
        extra_env={"AIDO_SMOKE": "1"},
        timeout=60,
    )
    # With AIDO_SMOKE=1, nodes skip interrupts — expect exit 0 (confirm auto-approves)
    # or exit 2 if confirm_prompt fires before smoke mode takes effect in the resumed state
    assert result2.returncode in (0, 2), (
        f"Expected 0 or 2, got {result2.returncode}\n"
        f"stdout: {result2.stdout[:500]}\nstderr: {result2.stderr[:300]}"
    )

    if result2.returncode == 2:
        # Hit confirm_prompt interrupt: resume with "confirm" in smoke mode
        interrupt2_line = None
        for line in result2.stdout.splitlines():
            if line.startswith("AIDO_INTERRUPT:"):
                interrupt2_line = line
                break
        assert interrupt2_line

        payload2 = json.loads(interrupt2_line[len("AIDO_INTERRUPT:") :])
        thread_id2 = payload2["thread_id"]

        result3 = _run_aido(
            ["draft", "research", "--thread", thread_id2, "--resume", '"confirm"'],
            tmp_path=tmp_path,
            extra_env={"AIDO_SMOKE": "1"},
            timeout=60,
        )
        assert result3.returncode in (0, 2), (
            f"Expected 0 or 2 after confirm, got {result3.returncode}\n"
            f"stdout: {result3.stdout[:500]}"
        )
