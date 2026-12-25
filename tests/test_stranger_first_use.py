"""Stranger first-use tests in an ordinary user Git repository."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _stranger_env(tmp_path: Path) -> dict[str, str]:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {
        "PATH": f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}",
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "XDG_STATE_HOME": str(tmp_path / "xdg-state"),
        "XDG_CACHE_HOME": str(tmp_path / "xdg-cache"),
        "AIDO_SMOKE": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
    }
    return env


@pytest.mark.integration
def test_stranger_first_use_in_user_git_repo_draft_and_research_smoke(tmp_path: Path):
    repo = tmp_path / "user-repo"
    repo.mkdir()
    env = _stranger_env(tmp_path)
    subprocess.run(["git", "init", "-q"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, env=env, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo, env=env, check=True
    )
    (repo / "README.md").write_text("# Sample Project\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, env=env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, env=env, check=True)

    aido_bin = str(Path(sys.executable).parent / "aido")
    draft = subprocess.run(
        [aido_bin, "draft", "research", "Synthetic distributed caching comparison", "--smoke"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
    )
    assert draft.returncode == 0, f"draft failed:\nSTDOUT:\n{draft.stdout}\nSTDERR:\n{draft.stderr}"

    stub_path: Path | None = None
    for line in (draft.stdout + "\n" + draft.stderr).splitlines():
        if "[draft] Stub created:" in line:
            stub_path = Path(line.split("[draft] Stub created:", 1)[1].strip().strip("'"))
            break
    assert stub_path is not None and stub_path.is_file(), (
        f"stub not created:\n{draft.stdout}\n{draft.stderr}"
    )

    research = subprocess.run(
        [aido_bin, "research", "--smoke", "--stub", str(stub_path)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=90,
    )
    assert research.returncode == 0, (
        f"research failed:\nSTDOUT:\n{research.stdout}\nSTDERR:\n{research.stderr}"
    )

    content = stub_path.read_text(encoding="utf-8")
    assert 'doc:region name="body" kind="replaceable"' in content
    assert "(synthesis will populate this region)" not in content
    assert "Provenance" in content or "provenance" in content.lower()
