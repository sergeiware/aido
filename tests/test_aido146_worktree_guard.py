"""TASK-0: the session-scoped worktree-leak guard must be robust to concurrent edits.

Root cause of the flaky `test_wrap_node` ERROR: `assert_no_worktree_changes`
diffed the whole-tree `git status` before/after the session, so a concurrent
session editing the shared worktree (unstaged edits + untracked files) tripped the
guard at session teardown — a false positive attributed to whatever test was at
the boundary.

The fix narrows the guard to *test-attributable* leak signatures (stray `build/*`
branches + commits authored by a test identity), which a concurrent real session
never produces. These tests pin that behavior:

  - concurrent unstaged edits + untracked files → NOT flagged (the bug fix);
  - a real-author commit (concurrent session committing) → NOT flagged;
  - a stray `build/*` branch → flagged (TASK-0 leak);
  - a test-identity commit → flagged (TASK-0 leak).

Derived from the TASK-0 root cause + fix intent, not the implementation.
"""

import subprocess

import pytest

from tests.conftest import (
    _capture_worktree_leak_signature,
    _detect_worktree_leaks,
    _git_build_branches,
    _git_test_authored_commits,
)


def _git(repo, *args, author_name="Real Dev", author_email="dev@example.com"):
    """Run a git command in *repo* with an explicit author identity + clean env."""
    env = {
        "GIT_AUTHOR_NAME": author_name,
        "GIT_AUTHOR_EMAIL": author_email,
        "GIT_COMMITTER_NAME": author_name,
        "GIT_COMMITTER_EMAIL": author_email,
        "HOME": str(repo),  # avoid reading the real ~/.gitconfig
        "GIT_CONFIG_GLOBAL": str(repo / ".gitconfig_absent"),
        "GIT_CONFIG_SYSTEM": str(repo / ".gitconfig_absent"),
        "PATH": __import__("os").environ.get("PATH", ""),
    }
    return subprocess.run(
        ["git", *args], cwd=str(repo), capture_output=True, text=True, env=env, check=False
    )


@pytest.fixture
def repo(tmp_path):
    """A throwaway git repo with one real-author commit."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("hello\n")
    _git(tmp_path, "add", "f.txt")
    _git(tmp_path, "commit", "-qm", "initial")
    return tmp_path


# ---------------------------------------------------------------------------
# _detect_worktree_leaks — pure comparison
# ---------------------------------------------------------------------------


class TestDetectWorktreeLeaks:
    def test_no_change_no_leak(self):
        sig = {"build_branches": {"build/main/x"}, "test_commits": {"abc"}}
        assert _detect_worktree_leaks(sig, dict(sig)) == []

    def test_new_build_branch_flagged(self):
        before = {"build_branches": set(), "test_commits": set()}
        after = {"build_branches": {"build/main/ag-1"}, "test_commits": set()}
        leaks = _detect_worktree_leaks(before, after)
        assert len(leaks) == 1
        assert "build/main/ag-1" in leaks[0]

    def test_new_test_commit_flagged(self):
        before = {"build_branches": set(), "test_commits": {"sha-old"}}
        after = {"build_branches": set(), "test_commits": {"sha-old", "sha-new"}}
        leaks = _detect_worktree_leaks(before, after)
        assert len(leaks) == 1
        assert "sha-new" in leaks[0]

    def test_pre_existing_signatures_not_reflagged(self):
        # A build branch / test commit that existed BEFORE the session is not a leak.
        sig = {"build_branches": {"build/old"}, "test_commits": {"old-sha"}}
        assert _detect_worktree_leaks(sig, dict(sig)) == []


# ---------------------------------------------------------------------------
# _capture_worktree_leak_signature — robust to concurrent edits (the bug fix)
# ---------------------------------------------------------------------------


class TestConcurrentEditsIgnored:
    def test_unstaged_edits_and_untracked_files_not_a_leak(self, repo):
        """THE TASK-0 fix: a concurrent session's unstaged edits + untracked files
        must NOT trip the guard."""
        before = _capture_worktree_leak_signature(repo)

        # Simulate a concurrent session editing the shared worktree.
        (repo / "f.txt").write_text("hello, modified by another session\n")  # unstaged ' M'
        (repo / "test_aido999_new.py").write_text("# untracked file from r-aido-2\n")  # '??'

        after = _capture_worktree_leak_signature(repo)
        assert _detect_worktree_leaks(before, after) == []

    def test_concurrent_real_author_commit_not_a_leak(self, repo):
        """A concurrent real session committing (real author) must NOT be flagged —
        only test-identity commits count."""
        before = _capture_worktree_leak_signature(repo)

        (repo / "g.txt").write_text("real work\n")
        _git(repo, "add", "g.txt")
        _git(
            repo, "commit", "-qm", "real session commit", author_email="contributor@example.invalid"
        )

        after = _capture_worktree_leak_signature(repo)
        assert _detect_worktree_leaks(before, after) == []


# ---------------------------------------------------------------------------
# _capture_worktree_leak_signature — still catches real test leaks
# ---------------------------------------------------------------------------


class TestRealLeaksCaught:
    def test_stray_build_branch_caught(self, repo):
        before = _capture_worktree_leak_signature(repo)
        _git(repo, "branch", "build/main/ag-1")  # TASK-0 go-graph leak signature
        after = _capture_worktree_leak_signature(repo)
        leaks = _detect_worktree_leaks(before, after)
        assert any("build/main/ag-1" in leak for leak in leaks)

    def test_test_identity_commit_caught(self, repo):
        before = _capture_worktree_leak_signature(repo)
        (repo / "leak.txt").write_text("leaked by a test\n")
        _git(repo, "add", "leak.txt")
        _git(
            repo,
            "commit",
            "-qm",
            "aido research leak",
            author_name="Test",
            author_email="test@test.com",  # TASK-0 leak signature
        )
        after = _capture_worktree_leak_signature(repo)
        leaks = _detect_worktree_leaks(before, after)
        assert any("test identity" in leak for leak in leaks)

    def test_build_branches_helper_lists_only_build_refs(self, repo):
        _git(repo, "branch", "build/main/x")
        _git(repo, "branch", "feature/not-a-leak")
        branches = _git_build_branches(repo)
        assert "build/main/x" in branches
        assert "feature/not-a-leak" not in branches

    def test_test_authored_commits_helper_excludes_real_author(self, repo):
        # repo's initial commit is real-author → not in the test set.
        assert _git_test_authored_commits(repo) == set()
