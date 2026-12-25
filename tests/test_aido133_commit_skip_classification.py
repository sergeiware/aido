"""TASK-0: commit_report git-skip classification + fail-loud config flag.

The research doc is written to disk *before* the git step, so a commit failure
never loses the artifact. This suite pins the classification + surfacing contract:

  - benign "nothing to commit" (idempotent re-run / unchanged doc) -> INFO
    ``commit_report_nothing_to_commit``, commit_status="nothing_to_commit", no alarm;
  - real failure (pre-commit-hook rejection, git error, failed `git add`) -> loud
    ERROR ``commit_report_commit_failed``, commit_status="failed", run-summary note;
  - commit_report.fail_on_commit_error (Option C, default False) gates whether a
    real failure also raises SystemExit (B behavior).

Derived from the TASK-0 roadmap entry + bug doc, not the implementation.
"""

import subprocess

import pytest
import structlog

from aido.nodes import research
from aido.nodes.research import _is_benign_commit_skip, commit_report_node
from aido.research_config import CommitReportConfig, ResearchConfig

_SYNTHESIS = "## Temporal Scope\n\nPrimary: 2026.\n\n## Executive Summary\n\n1. Finding one.\n"

_MARKERED_STUB = """\
---
title: "Test Research"
category: research
status: stub
source: stub
date: 2026-01-01
template_version: "research-1.0.0"
---

# Test Research

<!-- doc:region name="context" kind="immutable" -->

## Context

**Background:** Some background context here.

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

(none yet)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->

## Appendix: Research Prompt

- **Registry ID:** R-1
- **Model:** Opus

Full prompt text here.

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""


def _fake_run(*, add_rc=0, commit_rc=0, commit_stdout="", commit_stderr="", root="/tmp"):
    """Build a subprocess.run stub that routes by git subcommand."""

    def _R(rc, out="", err=""):
        return type("R", (), {"returncode": rc, "stdout": out, "stderr": err})()

    def fake(args, **kw):
        a = list(args) if isinstance(args, (list, tuple)) else []
        if a[:3] == ["git", "rev-parse", "--show-toplevel"]:
            return _R(0, root)
        if a[:2] == ["git", "add"]:
            return _R(add_rc, "", "" if add_rc == 0 else "fatal: pathspec error")
        if a[:2] == ["git", "commit"]:
            return _R(commit_rc, commit_stdout, commit_stderr)
        if a[:3] == ["git", "rev-parse", "--short"]:
            return _R(0, "abc1234")
        return _R(0, "")

    return fake


def _run(tmp_path, monkeypatch, *, fail_on_commit_error=False, **run_kw):
    monkeypatch.setattr(research, "push_cc_events_async", lambda **kw: None)
    monkeypatch.setattr(research, "_record_usage", lambda **kw: None)
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(subprocess, "run", _fake_run(root=str(tmp_path), **run_kw))
    report = tmp_path / "report.md"
    report.write_text(_MARKERED_STUB, encoding="utf-8")

    cfg = ResearchConfig()
    cfg.commit_report.fail_on_commit_error = fail_on_commit_error
    state = {
        "research_prompt": "test query",
        "jira_key": "",
        "report_path": str(report),
        "claude_findings": _SYNTHESIS,
        "merged_report": _SYNTHESIS,
        "research_config": cfg.to_dict(),
        "token_usage_log": [{"model": "opus", "input_tokens": 10, "output_tokens": 20}],
        "messages": [],
    }
    return state, report


# ---------------------------------------------------------------------------
# benign-skip classifier
# ---------------------------------------------------------------------------


class TestIsBenignCommitSkip:
    def test_nothing_to_commit_on_stdout(self):
        assert _is_benign_commit_skip("nothing to commit, working tree clean", "") is True

    def test_nothing_added_to_commit(self):
        assert _is_benign_commit_skip("nothing added to commit but untracked files present", "")

    def test_hook_rejection_is_not_benign(self):
        assert _is_benign_commit_skip("", "pre-commit hook failed: ruff errors") is False

    def test_empty_output_is_not_benign(self):
        assert _is_benign_commit_skip("", "") is False


# ---------------------------------------------------------------------------
# commit_report_node classification + surfacing
# ---------------------------------------------------------------------------


class TestCommitClassification:
    def test_success_sets_committed(self, tmp_path, monkeypatch):
        with structlog.testing.capture_logs() as cap:
            state, _ = _run(tmp_path, monkeypatch, commit_rc=0)
            cmd = commit_report_node(state)
        assert cmd.update["commit_status"] == "committed"
        assert any(e["event"] == "commit_report_committed" for e in cap)

    def test_benign_nothing_to_commit_is_info_not_alarm(self, tmp_path, monkeypatch):
        with structlog.testing.capture_logs() as cap:
            state, _ = _run(
                tmp_path,
                monkeypatch,
                commit_rc=1,
                commit_stdout="nothing to commit, working tree clean",
            )
            cmd = commit_report_node(state)
        assert cmd.update["commit_status"] == "nothing_to_commit"
        evs = [e for e in cap if e["event"] == "commit_report_nothing_to_commit"]
        assert len(evs) == 1
        assert evs[0]["log_level"] == "info"
        # benign must NOT raise the failure alarm or add the ⚠ run-summary note
        assert not any(e["event"] == "commit_report_commit_failed" for e in cap)
        assert "Git commit FAILED" not in cmd.update["reflect_output"]

    def test_real_failure_is_loud_error(self, tmp_path, monkeypatch):
        with structlog.testing.capture_logs() as cap:
            state, _ = _run(
                tmp_path,
                monkeypatch,
                commit_rc=1,
                commit_stderr="pre-commit hook rejected: ruff",
            )
            cmd = commit_report_node(state)
        assert cmd.update["commit_status"] == "failed"
        evs = [e for e in cap if e["event"] == "commit_report_commit_failed"]
        assert len(evs) == 1
        assert evs[0]["log_level"] == "error"
        assert evs[0]["stage"] == "commit"
        # run-summary surfaces the failure
        assert "Git commit FAILED" in cmd.update["reflect_output"]

    def test_git_add_failure_is_real_failure(self, tmp_path, monkeypatch):
        with structlog.testing.capture_logs() as cap:
            state, _ = _run(tmp_path, monkeypatch, add_rc=1)
            cmd = commit_report_node(state)
        assert cmd.update["commit_status"] == "failed"
        evs = [e for e in cap if e["event"] == "commit_report_commit_failed"]
        assert len(evs) == 1
        assert evs[0]["stage"] == "add"


# ---------------------------------------------------------------------------
# Option C — fail_on_commit_error config flag
# ---------------------------------------------------------------------------


class TestFailOnCommitErrorFlag:
    def test_real_failure_raises_when_flag_set(self, tmp_path, monkeypatch):
        state, _ = _run(
            tmp_path,
            monkeypatch,
            fail_on_commit_error=True,
            commit_rc=1,
            commit_stderr="pre-commit hook rejected",
        )
        with pytest.raises(SystemExit, match="git commit failed"):
            commit_report_node(state)

    def test_real_failure_continues_when_flag_unset(self, tmp_path, monkeypatch):
        state, _ = _run(
            tmp_path,
            monkeypatch,
            fail_on_commit_error=False,
            commit_rc=1,
            commit_stderr="pre-commit hook rejected",
        )
        cmd = commit_report_node(state)  # must not raise
        assert cmd.update["commit_status"] == "failed"

    def test_benign_does_not_raise_even_with_flag_set(self, tmp_path, monkeypatch):
        state, _ = _run(
            tmp_path,
            monkeypatch,
            fail_on_commit_error=True,
            commit_rc=1,
            commit_stdout="nothing to commit, working tree clean",
        )
        cmd = commit_report_node(state)  # benign → no raise even in strict mode
        assert cmd.update["commit_status"] == "nothing_to_commit"


# ---------------------------------------------------------------------------
# config round-trip
# ---------------------------------------------------------------------------


class TestCommitReportConfig:
    def test_default_is_log_and_continue(self):
        assert CommitReportConfig().fail_on_commit_error is False

    def test_from_dict_round_trip(self):
        cfg = ResearchConfig.from_dict({"commit_report": {"fail_on_commit_error": True}})
        assert cfg.commit_report.fail_on_commit_error is True

    def test_from_dict_default_when_absent(self):
        cfg = ResearchConfig.from_dict({})
        assert cfg.commit_report.fail_on_commit_error is False
