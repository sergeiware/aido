"""Tests for pure helper functions in nodes.py and cli_backends.py."""

import subprocess
from pathlib import Path
from unittest.mock import patch

import aido.__version__ as version_module
from aido.__version__ import __version__, version_info
from aido.cli_backends import (
    CTX_MAX_HISTORY,
    CLIResponse,
    ProgressTracker,
    RunMetadata,
    UsageTracker,
    _active_log,
    _active_tracker,
    _init_run_log,
    _log_call,
    _record_to_active_tracker,
    accumulate_usage,
    clear_pause,
    get_active_progress,
    get_run_log_path,
    is_paused,
    log_node_io,
    read_all_status,
    request_pause,
    trim_history,
)
from aido.nodes import (
    _build_loop_run_details,
    _extract_jira_section,
    _extract_verification_commands,
)
from aido.state import _merge_dicts


class TestExtractJiraSection:
    """Tests for _extract_jira_section helper."""

    def test_extracts_bold_heading(self):
        description = (
            "**Context:** Some context here\n"
            "**Requirements:** Build the thing\n"
            "**Acceptance Criteria:** Given X when Y then Z"
        )
        result = _extract_jira_section(description, "Requirements")
        assert "Build the thing" in result

    def test_extracts_markdown_heading(self):
        description = (
            "## Context\nSome context\n\n"
            "## Requirements\nBuild the thing\n\n"
            "## Constraints\nDon't break stuff"
        )
        result = _extract_jira_section(description, "Requirements")
        assert "Build the thing" in result

    def test_returns_empty_for_missing_section(self):
        description = "## Context\nSome context\n"
        result = _extract_jira_section(description, "Requirements")
        assert result == ""

    def test_returns_empty_for_empty_description(self):
        assert _extract_jira_section("", "Requirements") == ""

    def test_returns_empty_for_none_description(self):
        assert _extract_jira_section(None, "Requirements") == ""

    def test_extracts_multiline_content(self):
        description = (
            "## Scope\n"
            "- file1.rs (new)\n"
            "- file2.rs (modify)\n"
            "- file3.rs (modify)\n\n"
            "## Constraints\nKeep it simple"
        )
        result = _extract_jira_section(description, "Scope")
        assert "file1.rs" in result
        assert "file3.rs" in result

    def test_extracts_last_section(self):
        description = "## Context\nSome context\n\n## Out of Scope\nDon't build X\nDon't build Y"
        result = _extract_jira_section(description, "Out of Scope")
        assert "Don't build X" in result
        assert "Don't build Y" in result


class TestTrimHistory:
    """Tests for trim_history helper."""

    def test_short_history_unchanged(self):
        history = "--- Loop 1 ---\nSome findings"
        assert trim_history(history) == history

    def test_trims_oldest_sections_first(self):
        sections = []
        for i in range(10):
            sections.append(f"--- Loop {i + 1} ---\n" + "x" * 2000)
        history = "\n\n---".join(sections)
        result = trim_history(history, max_chars=8000)
        assert len(result) <= 8000 + 100  # Allow for trimmed marker
        assert "Loop 10" in result  # Newest preserved
        assert "earlier sections trimmed" in result

    def test_single_oversized_section_takes_tail(self):
        history = "x" * 20000
        result = trim_history(history, max_chars=5000)
        assert len(result) == 5000

    def test_preserves_all_when_under_limit(self):
        history = "--- Loop 1 ---\nA\n\n------Loop 2 ---\nB"
        result = trim_history(history, max_chars=CTX_MAX_HISTORY)
        assert result == history

    def test_empty_history(self):
        assert trim_history("") == ""


class TestAccumulateUsage:
    """Tests for accumulate_usage helper."""

    def test_accumulates_claude_tokens(self):
        totals = {}
        resp = CLIResponse(
            content="hello",
            model="opus",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 100, "output_tokens": 50},
            duration_ms=1500,
        )
        accumulate_usage(totals, resp, "test_call")
        assert totals["claude-code"]["input_tokens"] == 100
        assert totals["claude-code"]["output_tokens"] == 50
        assert totals["claude-code"]["calls"] == 1
        assert totals["claude-code"]["duration_ms"] == 1500
        assert len(totals["calls"]) == 1
        assert totals["calls"][0]["label"] == "test_call"

    def test_accumulates_gemini_tokens(self):
        totals = {}
        resp = CLIResponse(
            content="hello",
            model="gemini-3.1-pro",
            backend="gemini-cli",
            success=True,
            usage={"input_tokens": 8000, "output_tokens": 200},
            duration_ms=4000,
        )
        accumulate_usage(totals, resp, "gemini_pass_1")
        assert totals["gemini-cli"]["input_tokens"] == 8000
        assert totals["gemini-cli"]["output_tokens"] == 200

    def test_accumulates_multiple_calls(self):
        totals = {}
        for i in range(3):
            resp = CLIResponse(
                content="x" * 30,
                model="opus",
                backend="claude-code",
                success=True,
                usage={"input_tokens": 100, "output_tokens": 50},
                duration_ms=1000,
            )
            accumulate_usage(totals, resp, f"call_{i}")
        assert totals["claude-code"]["input_tokens"] == 300
        assert totals["claude-code"]["output_tokens"] == 150
        assert totals["claude-code"]["calls"] == 3
        assert totals["claude-code"]["duration_ms"] == 3000
        assert len(totals["calls"]) == 3

    def test_mixed_backends(self):
        totals = {}
        accumulate_usage(
            totals,
            CLIResponse(
                content="x" * 30,
                model="opus",
                backend="claude-code",
                success=True,
                usage={"input_tokens": 100, "output_tokens": 50},
                duration_ms=1000,
            ),
            "claude_call",
        )
        accumulate_usage(
            totals,
            CLIResponse(
                content="x" * 30,
                model="gemini-pro",
                backend="gemini-cli",
                success=True,
                usage={"input_tokens": 8000, "output_tokens": 200},
                duration_ms=4000,
            ),
            "gemini_call",
        )
        assert totals["claude-code"]["input_tokens"] == 100
        assert totals["gemini-cli"]["input_tokens"] == 8000
        assert len(totals["calls"]) == 2

    def test_skips_when_no_usage(self):
        totals = {}
        resp = CLIResponse(
            content="hello",
            model="opus",
            backend="claude-code",
            success=True,
        )
        accumulate_usage(totals, resp, "no_usage")
        assert "claude-code" not in totals

    def test_accumulates_cost(self):
        totals = {}
        resp = CLIResponse(
            content="x" * 30,
            model="opus",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 100, "output_tokens": 50},
            duration_ms=1000,
            cost_usd=0.015,
        )
        accumulate_usage(totals, resp, "costly_call")
        assert totals["claude-code"]["cost_usd"] == 0.015


class TestUsageTracker:
    """Tests for UsageTracker context manager."""

    def test_context_manager_sets_active_tracker(self):
        assert _active_tracker.get() is None
        tracker = UsageTracker()
        with tracker:
            assert _active_tracker.get() is tracker
        assert _active_tracker.get() is None

    def test_auto_records_via_record_to_active(self):
        tracker = UsageTracker()
        resp = CLIResponse(
            content="x" * 30,
            model="opus",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 500, "output_tokens": 100},
            duration_ms=2000,
        )
        with tracker:
            _record_to_active_tracker(resp, "test_call")
        assert tracker.totals["claude-code"]["input_tokens"] == 500
        assert tracker.totals["claude-code"]["calls"] == 1

    def test_no_tracker_active_is_noop(self):
        resp = CLIResponse(
            content="x" * 30,
            model="opus",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 500, "output_tokens": 100},
        )
        # Should not raise
        _record_to_active_tracker(resp, "orphan_call")

    def test_summary_format(self):
        tracker = UsageTracker()
        with tracker:
            tracker.record(
                CLIResponse(
                    content="x" * 30,
                    model="opus",
                    backend="claude-code",
                    success=True,
                    usage={"input_tokens": 1000, "output_tokens": 200},
                    duration_ms=3000,
                ),
                "call_1",
            )
            tracker.record(
                CLIResponse(
                    content="x" * 30,
                    model="gemini-pro",
                    backend="gemini-cli",
                    success=True,
                    usage={"input_tokens": 8000, "output_tokens": 500},
                    duration_ms=4000,
                ),
                "call_2",
            )
        summary = tracker.summary()
        assert "Claude" in summary
        assert "Gemini" in summary
        assert "1,000 in" in summary
        assert "Total" in summary

    def test_summary_empty_tracker(self):
        tracker = UsageTracker()
        assert "No usage data" in tracker.summary()

    def test_nested_trackers_isolated(self):
        outer = UsageTracker()
        inner = UsageTracker()
        resp = CLIResponse(
            content="x" * 30,
            model="opus",
            backend="claude-code",
            success=True,
            usage={"input_tokens": 100, "output_tokens": 50},
            duration_ms=1000,
        )
        with outer:
            _record_to_active_tracker(resp, "outer_call")
            with inner:
                _record_to_active_tracker(resp, "inner_call")
            # After inner exits, outer is restored
            _record_to_active_tracker(resp, "outer_call_2")
        assert inner.totals["claude-code"]["calls"] == 1
        assert outer.totals["claude-code"]["calls"] == 2


class TestProgressTracker:
    """Tests for ProgressTracker context manager and status file."""

    def test_context_manager_sets_active(self):
        assert get_active_progress() is None
        p = ProgressTracker(graph_type="research", thread_id="test1")
        with p:
            assert get_active_progress() is p
        assert get_active_progress() is None

    def test_progress_updates_active_nodes(self):
        p = ProgressTracker(graph_type="research", thread_id="test2")
        with p:
            p.progress(
                "claude_research", "search", iteration=3, max_iterations=10, detail="round 3"
            )
            assert "claude_research" in p._active
            assert p._active["claude_research"]["phase"] == "search"
            assert p._active["claude_research"]["iteration"] == 3

    def test_node_done_moves_to_completed(self):
        p = ProgressTracker(graph_type="research", thread_id="test3")
        with p:
            p.progress("prompt_crafting", "running")
            p.node_done("prompt_crafting", 12.5, "ok")
            assert len(p._completed) == 1
            assert p._completed[0]["name"] == "prompt_crafting"
            assert p._completed[0]["duration_s"] == 12.5
            assert "prompt_crafting" not in p._active

    def test_set_loop(self):
        p = ProgressTracker(graph_type="research", thread_id="test4", max_loops=3)
        with p:
            assert p.loop == 1
            p.set_loop(2)
            assert p.loop == 2

    def test_to_dict_serializable(self):
        import json

        p = ProgressTracker(graph_type="research", thread_id="test5", query="test query")
        with p:
            p.progress("node_a", "phase_1")
            d = p.to_dict()
        # Must be JSON-serializable
        json.dumps(d)
        assert d["graph_type"] == "research"
        assert d["query"] == "test query"

    def test_status_row_written_and_marked_completed(self):
        # TASK-0 T-03: status lives in the aido.run_status row, not a file. The row
        # is 'running' inside the context and marked 'completed' (kept) on exit.
        from aido.run_status_store import list_runs, read_running

        p = ProgressTracker(graph_type="research", thread_id="test_status_file")
        with p:
            assert any(s.get("thread_id") == "test_status_file" for s in read_running())
        # Marked completed on exit — gone from `aido status`, kept in `aido runs`.
        assert not any(s.get("thread_id") == "test_status_file" for s in read_running())
        assert any(r["thread_id"] == "test_status_file" for r in list_runs())

    def test_read_all_status_finds_active(self):
        p = ProgressTracker(graph_type="research", thread_id="test_read_all")
        with p:
            statuses = read_all_status()
            found = any(s.get("thread_id") == "test_read_all" for s in statuses)
            assert found

    def test_format_display(self):
        p = ProgressTracker(
            graph_type="research",
            thread_id="test_fmt",
            query="test query",
            plan=["step_a", "step_b", "step_c"],
        )
        with p:
            p.node_done("step_a", 10.0)
            p.progress("step_b", "working", iteration=2, max_iterations=5)
            display = p.format_display()
        assert "✓ step_a" in display
        assert "◉" in display
        assert "○ step_c" in display


class TestBuildLoopRunDetails:
    """Tests for _build_loop_run_details helper."""

    def test_includes_loop_number(self):
        result = _build_loop_run_details(2, {})
        assert "### Loop 2" in result

    def test_includes_models_used(self):
        stats = {"claude_brief_model": "opus", "gemini_model": "gemini-3-flash"}
        result = _build_loop_run_details(1, stats)
        assert "opus" in result
        assert "gemini-3-flash" in result

    def test_includes_iteration_counts(self):
        stats = {"claude_search_iterations": 5, "gemini_passes": 2}
        result = _build_loop_run_details(1, stats)
        assert "search iterations: 5" in result
        assert "gemini passes: 2" in result

    def test_includes_errors(self):
        stats = {"claude_error": "timed out"}
        result = _build_loop_run_details(1, stats)
        assert "timed out" in result

    def test_includes_usage_from_tracker(self):
        tracker = UsageTracker()
        tracker.totals = {
            "claude-code": {
                "input_tokens": 1000,
                "output_tokens": 200,
                "calls": 2,
                "duration_ms": 5000,
            },
        }
        result = _build_loop_run_details(1, {}, tracker)
        assert "1,000 in" in result
        assert "200 out" in result

    def test_empty_stats(self):
        result = _build_loop_run_details(1, {})
        assert "### Loop 1" in result
        assert "Run History" in result


class TestRunLogger:
    """Tests for the run log file system."""

    def test_init_creates_log_file(self):
        import os

        log_path = _init_run_log("test_log_init")
        assert os.path.exists(log_path)
        with open(log_path) as f:
            content = f.read()
        assert "test_log_init" in content
        assert "started at" in content
        os.remove(log_path)

    def test_log_call_writes_entry(self):
        import os

        log_path = _init_run_log("test_log_call")
        token = _active_log.set(log_path)
        try:
            resp = CLIResponse(
                content="x" * 50,
                model="sonnet",
                backend="claude-code",
                success=True,
                usage={"input_tokens": 100, "output_tokens": 50},
                duration_ms=2000,
            )
            _log_call("claude", "sonnet", __import__("time").time() - 2, resp)
            with open(log_path) as f:
                content = f.read()
            assert "claude:sonnet" in content
            assert "OK" in content
            assert "tokens=100in/50out" in content
        finally:
            _active_log.reset(token)
            os.remove(log_path)

    def test_log_call_records_errors(self):
        import os

        log_path = _init_run_log("test_log_err")
        token = _active_log.set(log_path)
        try:
            resp = CLIResponse(
                content="",
                model="opus",
                backend="claude-code",
                success=False,
                error="timed out (120s)",
            )
            _log_call("claude", "opus", __import__("time").time() - 5, resp)
            with open(log_path) as f:
                content = f.read()
            assert "ERR: timed out" in content
        finally:
            _active_log.reset(token)
            os.remove(log_path)

    def test_log_call_noop_without_active_log(self):
        # Should not raise when no log is active
        resp = CLIResponse(
            content="x" * 30,
            model="sonnet",
            backend="claude-code",
            success=True,
        )
        _log_call("claude", "sonnet", __import__("time").time(), resp)

    def test_get_run_log_path(self):
        import os

        assert get_run_log_path() is None
        log_path = _init_run_log("test_get_path")
        token = _active_log.set(log_path)
        try:
            assert get_run_log_path() == log_path
        finally:
            _active_log.reset(token)
            os.remove(log_path)


class TestLogNodeIO:
    """Tests for node I/O snapshot logging."""

    def test_saves_snapshot_with_active_log(self, _aido_home_isolation):
        import json
        import os
        import shutil

        log_path = _init_run_log("test_snapshot")
        assert Path(log_path).is_relative_to(_aido_home_isolation)
        token = _active_log.set(log_path)
        try:
            snap_path = log_node_io(
                "synthesis",
                "test prompt content",
                "test response content",
                model="opus",
                loop=1,
                extra={"chars": 42},
            )
            assert snap_path is not None
            assert Path(snap_path).is_relative_to(_aido_home_isolation)
            assert os.path.exists(snap_path)
            assert "/node-io/" in snap_path
            assert "/snapshots/" not in snap_path
            with open(snap_path) as f:
                data = json.load(f)
            assert data["node"] == "synthesis"
            assert data["model"] == "opus"
            assert data["loop"] == 1
            assert data["prompt"] == "test prompt content"
            assert data["response"] == "test response content"
            assert data["extra"]["chars"] == 42
            assert data["prompt_chars"] == len("test prompt content")
            assert data["response_chars"] == len("test response content")
        finally:
            _active_log.reset(token)
            os.remove(log_path)
            snap_dir = os.path.dirname(snap_path)
            if os.path.isdir(snap_dir):
                shutil.rmtree(snap_dir)

    def test_returns_none_without_active_log(self):
        result = log_node_io("test_node", "prompt", "response")
        assert result is None

    def test_auto_increments_sequence(self):
        import os
        import shutil

        log_path = _init_run_log("test_seq")
        token = _active_log.set(log_path)
        try:
            p1 = log_node_io("node_a", "p1", "r1")
            p2 = log_node_io("node_b", "p2", "r2")
            assert p1 is not None and p2 is not None
            assert "000_node_a" in os.path.basename(p1)
            assert "001_node_b" in os.path.basename(p2)
        finally:
            _active_log.reset(token)
            os.remove(log_path)
            snap_dir = os.path.dirname(p1)
            if os.path.isdir(snap_dir):
                shutil.rmtree(snap_dir)


class TestExtractVerificationCommands:
    """Tests for _extract_verification_commands helper."""

    def test_extracts_commands_from_code_block(self):
        description = "## Verification\n```bash\ncargo test --workspace\ncargo clippy\n```\n"
        cmds = _extract_verification_commands(description)
        assert cmds == ["cargo test --workspace", "cargo clippy"]

    def test_extracts_inline_code_list_items(self):
        description = "## Verification\n- `cargo test --workspace`\n- `cargo clippy`\n"
        cmds = _extract_verification_commands(description)
        assert cmds == ["cargo test --workspace", "cargo clippy"]


class TestRunMetadata:
    """Tests for cumulative time tracking across pause/resume cycles."""

    @staticmethod
    def _unique_id(prefix="test_meta"):
        import uuid

        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def test_create_fresh_metadata(self):
        rm = RunMetadata.load_or_create(self._unique_id())
        assert len(rm.sessions) == 0
        assert rm.pause_count == 0

    def test_start_and_end_session(self):
        rm = RunMetadata.load_or_create(self._unique_id())
        rm.start_session()
        assert len(rm.sessions) == 1
        assert rm.sessions[0]["started_at"] is not None
        rm.end_session()
        assert rm.sessions[0]["ended_at"] is not None
        assert rm.sessions[0]["wall_clock_s"] >= 0

    def test_pause_increments_count(self):
        rm = RunMetadata.load_or_create(self._unique_id())
        rm.start_session()
        rm.end_session(paused=True)
        assert rm.pause_count == 1
        rm.start_session()
        rm.end_session(paused=True)
        assert rm.pause_count == 2

    def test_summary_format(self):
        rm = RunMetadata.load_or_create(self._unique_id())
        rm.start_session()
        rm.end_session()
        summary = rm.summary()
        assert "Total wall clock:" in summary
        assert "session(s)" in summary

    def test_save_and_reload(self):
        thread_id = self._unique_id("test_persist")
        stored = {}

        def load_metadata(_thread_id):
            return stored.get(_thread_id)

        def write_metadata(saved_thread_id, metadata):
            stored[saved_thread_id] = metadata

        with (
            patch("aido.run_status_store.load_run_metadata", side_effect=load_metadata),
            patch("aido.run_status_store.write_run_metadata", side_effect=write_metadata),
        ):
            rm = RunMetadata.load_or_create(thread_id)
            rm.start_session()
            rm.end_session(paused=True)
            rm2 = RunMetadata.load_or_create(thread_id)

        assert len(rm2.sessions) == 1
        assert rm2.pause_count == 1

    def test_llm_time_from_usage_tracker(self):
        rm = RunMetadata.load_or_create(self._unique_id())
        rm.start_session()
        mock_tracker = type(
            "MockTracker",
            (),
            {"totals": {"claude": {"duration_ms": 5000}, "gemini": {"duration_ms": 3000}}},
        )()
        rm.end_session(usage_tracker=mock_tracker)
        assert rm.total_llm_time_s == 8.0


class TestPauseSignals:
    """Tests for pause signal file mechanism."""

    def test_pause_lifecycle(self):
        thread_id = "test_pause_lifecycle"
        assert not is_paused(thread_id)
        request_pause(thread_id)
        assert is_paused(thread_id)
        clear_pause(thread_id)
        assert not is_paused(thread_id)

    def test_clear_nonexistent_pause(self):
        # Should not raise
        clear_pause("nonexistent_thread_id_xyz")


class TestExtractVerificationCommandsEmpty:
    def test_returns_empty_when_no_verification_section(self):
        description = "## Requirements\nBuild stuff\n"
        cmds = _extract_verification_commands(description)
        assert cmds == []

    def test_returns_empty_for_empty_description(self):
        cmds = _extract_verification_commands("")
        assert cmds == []

    def test_skips_blank_lines_in_code_block(self):
        description = "## Verification\n```\ncargo test\n\ncargo clippy\n```\n"
        cmds = _extract_verification_commands(description)
        assert cmds == ["cargo test", "cargo clippy"]


class TestMergeDicts:
    """Tests for _merge_dicts reducer used in parallel fan-in."""

    def test_merges_disjoint_dicts(self):
        result = _merge_dicts({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}

    def test_right_overwrites_left_on_conflict(self):
        result = _merge_dicts({"key": "old"}, {"key": "new"})
        assert result == {"key": "new"}

    def test_empty_left(self):
        result = _merge_dicts({}, {"b": 2})
        assert result == {"b": 2}

    def test_empty_right(self):
        result = _merge_dicts({"a": 1}, {})
        assert result == {"a": 1}

    def test_both_empty(self):
        result = _merge_dicts({}, {})
        assert result == {}

    def test_none_left(self):
        result = _merge_dicts(None, {"b": 2})
        assert result == {"b": 2}

    def test_none_right(self):
        result = _merge_dicts({"a": 1}, None)
        assert result == {"a": 1}


class TestVersionInfo:
    """Tests for version_info() traceability string."""

    def test_format_includes_version(self):
        info = version_info()
        assert info.startswith(f"aido {__version__}")

    def test_includes_git_sha_when_in_repo(self):
        info = version_info()
        # We're running in a git repo, so should have (g<sha>)
        assert "(g" in info
        assert info.endswith(")")

    def test_uses_aido_checkout_sha_when_called_from_another_repo(self, tmp_path, monkeypatch):
        other_repo = tmp_path / "other-repo"
        other_repo.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=other_repo, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.invalid"], cwd=other_repo, check=True
        )
        subprocess.run(["git", "config", "user.name", "Test"], cwd=other_repo, check=True)
        (other_repo / "README.md").write_text("other repo\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=other_repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=other_repo, check=True)

        aido_root = Path(version_module.__file__).resolve().parents[2]
        expected_sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=aido_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        other_sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=other_repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

        monkeypatch.chdir(other_repo)

        assert version_info() == f"aido {__version__} (g{expected_sha})"
        assert expected_sha != other_sha
