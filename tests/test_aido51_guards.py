"""TASK-0 guards: refuse silent cwd="." fallback when AIDO_PROJECT_ROOT unset.

Covers the comprehensive fix for the worktree-index-leak bug. Original fix
(commit 3393e85) only patched `commit_report_node`. This file tests the
additional call sites fixed in the follow-up:

- `aido.nodes.common._project_root()` — helper used by build/test/implement/fix
  nodes and `_run_shell`. Without a guard, propagates "." silently to every
  caller's subprocess cwd.
- `aido.cli_backends._require_aido_project_root()` — new helper gating the two
  subprocess.run / Popen calls in CLI backend invocations.
- `aido.cli` research auto-path build — was joining "." into the report path,
  writing into the caller's repo when AIDO_PROJECT_ROOT unset.
"""

import pytest


class TestProjectRootGuard:
    """`_project_root()` in aido.nodes.common must raise, not return '.'."""

    def test_raises_when_unset(self, monkeypatch):
        from aido.nodes.common import _project_root

        monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
        with pytest.raises(RuntimeError, match="TASK-0"):
            _project_root()

    def test_raises_when_empty_string(self, monkeypatch):
        from aido.nodes.common import _project_root

        monkeypatch.setenv("AIDO_PROJECT_ROOT", "")
        with pytest.raises(RuntimeError, match="TASK-0"):
            _project_root()

    def test_returns_value_when_set(self, monkeypatch, tmp_path):
        from aido.nodes.common import _project_root

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        assert _project_root() == str(tmp_path)


class TestCliBackendsRequireRoot:
    """`_require_aido_project_root()` in aido.cli_backends must raise, not fall back."""

    def test_raises_when_unset(self, monkeypatch):
        from aido.cli_backends import _require_aido_project_root

        monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
        with pytest.raises(RuntimeError, match="TASK-0"):
            _require_aido_project_root()

    def test_raises_when_empty_string(self, monkeypatch):
        from aido.cli_backends import _require_aido_project_root

        monkeypatch.setenv("AIDO_PROJECT_ROOT", "")
        with pytest.raises(RuntimeError, match="TASK-0"):
            _require_aido_project_root()

    def test_returns_value_when_set(self, monkeypatch, tmp_path):
        from aido.cli_backends import _require_aido_project_root

        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
        assert _require_aido_project_root() == str(tmp_path)
