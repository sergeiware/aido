"""Tests for invoke_claude, invoke_gemini, and _find_cli in cli_backends.py.

These mock subprocess.run/Popen to test JSON parsing, error handling, and usage
extraction without actually calling CLI tools.
"""

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from aido.cli_backends import (
    LogCallEntry,
    RunLog,
    _find_cli,
    _model_base_family,
    _tmpdir,
    aggregate_usage,
    estimate_costs,
    estimate_run_cost,
    load_all_run_logs,
    parse_run_log,
)


class TestTmpdir:
    """Tests for _tmpdir helper."""

    def test_returns_tmp_on_macos(self):
        with (
            patch("aido.cli_backends.platform.system", return_value="Darwin"),
            patch("aido.cli_backends.os.path.isdir", return_value=True),
        ):
            assert _tmpdir() == "/tmp"

    def test_falls_back_when_tmp_missing_on_macos(self):
        with (
            patch("aido.cli_backends.platform.system", return_value="Darwin"),
            patch("aido.cli_backends.os.path.isdir", return_value=False),
        ):
            import tempfile

            assert _tmpdir() == tempfile.gettempdir()

    def test_uses_gettempdir_on_linux(self):
        with patch("aido.cli_backends.platform.system", return_value="Linux"):
            import tempfile

            assert _tmpdir() == tempfile.gettempdir()


class TestFindCli:
    """Tests for _find_cli helper."""

    def test_returns_default_name(self):
        with patch.dict("os.environ", {}, clear=False):
            # Remove env var if present
            import os

            os.environ.pop("CLAUDE_CLI", None)
            assert _find_cli("claude", "CLAUDE_CLI") == "claude"

    def test_returns_env_override(self):
        with patch.dict("os.environ", {"CLAUDE_CLI": "/custom/claude"}):
            assert _find_cli("claude", "CLAUDE_CLI") == "/custom/claude"

    def test_gemini_env_override(self):
        with patch.dict("os.environ", {"GEMINI_CLI": "/opt/gemini"}):
            assert _find_cli("gemini", "GEMINI_CLI") == "/opt/gemini"


def _make_claude_json(content="hello", usage=None, duration_ms=None, cost=None):
    """Build a Claude CLI JSON response."""
    data = {"result": content, "subtype": "result"}
    if usage:
        data["usage"] = usage
    if duration_ms:
        data["duration_ms"] = duration_ms
    if cost is not None:
        data["total_cost_usd"] = cost
    return json.dumps(data)


def _make_stream_json(
    text_blocks: list[tuple[str, bool]],
    *,
    usage: dict | None = None,
    cost: float | None = None,
    duration_ms: int | None = None,
    subtype: str = "success",
) -> str:
    """Build a Claude CLI stream-json response (one JSON event per line).

    Args:
        text_blocks: list of (text, is_thinking) tuples, one per assistant turn.
        usage: token usage dict for the result event.
        cost: total_cost_usd for the result event.
        duration_ms: duration_ms for the result event.
        subtype: result event subtype ("success" or "error_max_turns").
    """
    lines = []
    for text, _is_thinking in text_blocks:
        lines.append(
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": text}],
                    },
                }
            )
        )
    result_event: dict = {"type": "result", "subtype": subtype}
    if usage is not None:
        result_event["usage"] = usage
    if cost is not None:
        result_event["total_cost_usd"] = cost
    if duration_ms is not None:
        result_event["duration_ms"] = duration_ms
    lines.append(json.dumps(result_event))
    return "\n".join(lines)


def _make_gemini_json(content="hello", tokens=None, latency_ms=None):
    """Build a Gemini CLI JSON response."""
    data = {"response": content}
    if tokens:
        data["stats"] = {
            "models": {
                "gemini-test": {
                    "tokens": tokens,
                    "api": {"totalLatencyMs": latency_ms or 1000, "totalRequests": 1},
                }
            }
        }
    return json.dumps(data)


SAMPLE_LOG = """\
=== aido 0.3.0 (gabcd5e377) run abc12345 started at 2026-03-13 00:48:08 ===
[00:48:38] claude:sonnet 30.5s OK content=3810ch tokens=3in/958out
[00:48:38] [snapshot] craft_prompt_brief → 001_craft_prompt_brief.json (1005→3810 chars)
[00:51:38] gemini:gemini-3.1-pro-medium 180.0s ERR: Gemini CLI timed out (180s) content=0ch
[00:52:03] gemini:gemini-3.1-pro-medium 172.9s OK content=11033ch tokens=41044in/3066out
[00:52:18] gemini-api:gemini-3.1-pro-medium 39.5s OK content=8120ch tokens=1285in/1961out
"""


class TestParseRunLog:
    """Tests for parse_run_log."""

    def test_parses_header(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text(SAMPLE_LOG, encoding="utf-8")
            run = parse_run_log(str(path))

        assert run is not None
        assert run.thread_id == "abc12345"
        assert run.started_at == "2026-03-13 00:48:08"

    def test_parses_successful_calls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text(SAMPLE_LOG, encoding="utf-8")
            run = parse_run_log(str(path))

        assert len(run.calls) == 4  # 1 claude + 1 gemini ERR + 1 gemini OK + 1 gemini-api
        # Claude call
        assert run.calls[0].backend == "claude"
        assert run.calls[0].model == "sonnet"
        assert run.calls[0].input_tokens == 3
        assert run.calls[0].output_tokens == 958
        assert run.calls[0].success is True

    def test_parses_error_calls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text(SAMPLE_LOG, encoding="utf-8")
            run = parse_run_log(str(path))

        # Gemini timeout (ERR, no tokens)
        assert run.calls[1].backend == "gemini"
        assert run.calls[1].success is False
        assert run.calls[1].input_tokens == 0
        assert run.calls[1].output_tokens == 0

    def test_parses_api_calls(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text(SAMPLE_LOG, encoding="utf-8")
            run = parse_run_log(str(path))

        # gemini-api call
        assert run.calls[3].backend == "gemini-api"
        assert run.calls[3].input_tokens == 1285
        assert run.calls[3].output_tokens == 1961

    def test_returns_none_for_missing_file(self):
        assert parse_run_log("/nonexistent/path.log") is None

    def test_returns_none_for_empty_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text("", encoding="utf-8")
            result = parse_run_log(str(path))
        assert result is None

    def test_skips_non_call_lines(self):
        log = (
            "=== aido 0.3.0 (g123) run test1 started at 2026-03-13 10:00:00 ===\n"
            "[10:00:01] [snapshot] something → file.json\n"
            "[10:00:02] [node] craft_prompt completed in 0.0s\n"
            "[10:00:03] claude:opus 5.0s OK content=100ch tokens=10in/20out\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.log"
            path.write_text(log, encoding="utf-8")
            run = parse_run_log(str(path))

        assert len(run.calls) == 1
        assert run.calls[0].model == "opus"


@pytest.mark.parametrize(
    "test_name",
    [
        "test_parses_header",
        "test_parses_successful_calls",
        "test_parses_error_calls",
        "test_parses_api_calls",
        "test_returns_none_for_empty_file",
        "test_skips_non_call_lines",
    ],
)
def test_parser_log_is_removed_on_exception(test_name, tmp_path, monkeypatch):
    # Exercise each real test's filesystem ownership when parsing aborts it.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    paths = []

    def fail_parsing(path):
        path = Path(path)
        assert path.is_file()
        paths.append(path)
        raise RuntimeError("parser failed")

    with patch(f"{__name__}.parse_run_log", side_effect=fail_parsing):
        with pytest.raises(RuntimeError, match="parser failed"):
            getattr(TestParseRunLog(), test_name)()

    assert len(paths) == 1
    assert not paths[0].exists()


class TestAggregateUsage:
    """Tests for aggregate_usage."""

    def test_aggregates_by_backend(self):
        run = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry("claude", "sonnet", 10.0, True, 100, 50, 200),
                LogCallEntry("claude", "opus", 20.0, True, 200, 100, 500),
                LogCallEntry("gemini-api", "gemini-3.1-pro-medium", 30.0, True, 300, 1000, 2000),
            ],
        )
        agg = aggregate_usage([run])

        assert agg["claude"]["input_tokens"] == 150
        assert agg["claude"]["output_tokens"] == 700
        assert agg["claude"]["calls"] == 2
        assert agg["gemini-api"]["input_tokens"] == 1000
        assert agg["gemini-api"]["output_tokens"] == 2000

    def test_counts_errors(self):
        run = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry("gemini", "gemini-3.1-pro-medium", 180.0, False, 0, 0, 0),
                LogCallEntry("gemini", "gemini-3.1-pro-medium", 170.0, True, 11000, 41000, 3000),
            ],
        )
        agg = aggregate_usage([run])

        assert agg["gemini"]["calls"] == 2
        assert agg["gemini"]["errors"] == 1

    def test_tracks_per_model(self):
        run = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry("claude", "sonnet", 10.0, True, 100, 50, 200),
                LogCallEntry("claude", "opus", 20.0, True, 200, 100, 500),
            ],
        )
        agg = aggregate_usage([run])

        assert "sonnet" in agg["claude"]["models"]
        assert "opus" in agg["claude"]["models"]
        assert agg["claude"]["models"]["sonnet"]["input_tokens"] == 50
        assert agg["claude"]["models"]["opus"]["output_tokens"] == 500

    def test_aggregates_across_runs(self):
        run1 = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry("claude", "sonnet", 10.0, True, 100, 50, 200),
            ],
        )
        run2 = RunLog(
            thread_id="t2",
            started_at="2026-03-13",
            log_path="/tmp/t2.log",
            calls=[
                LogCallEntry("claude", "sonnet", 15.0, True, 150, 75, 300),
            ],
        )
        agg = aggregate_usage([run1, run2])

        assert agg["claude"]["input_tokens"] == 125
        assert agg["claude"]["output_tokens"] == 500
        assert agg["claude"]["calls"] == 2

    def test_empty_runs(self):
        assert aggregate_usage([]) == {}


class TestLoadAllRunLogs:
    """Tests for load_all_run_logs."""

    def test_loads_from_aido_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "logs")
            os.makedirs(log_dir)
            with open(os.path.join(log_dir, "test1.log"), "w") as f:
                f.write(
                    "=== aido 0.3.0 (g123) run test1 started at 2026-03-13 10:00:00 ===\n"
                    "[10:00:01] claude:sonnet 5.0s OK content=100ch tokens=10in/20out\n"
                )

            with patch("aido.cli_backends._aido_data_dir", return_value=tmpdir):
                runs = load_all_run_logs()

            assert len(runs) == 1
            assert runs[0].thread_id == "test1"

    def test_skips_non_log_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = os.path.join(tmpdir, "logs")
            os.makedirs(log_dir)
            with open(os.path.join(log_dir, "test1.log"), "w") as f:
                f.write("=== aido 0.3.0 (g123) run test1 started at 2026-03-13 10:00:00 ===\n")
            with open(os.path.join(log_dir, "notes.txt"), "w") as f:
                f.write("not a log")

            with patch("aido.cli_backends._aido_data_dir", return_value=tmpdir):
                runs = load_all_run_logs()

            assert len(runs) == 1

    def test_returns_empty_when_no_dir(self):
        with patch("aido.cli_backends._aido_data_dir", return_value="/nonexistent"):
            assert load_all_run_logs() == []


class TestModelBaseFamily:
    """Tests for _model_base_family."""

    def test_gemini_31_pro_with_thinking(self):
        assert _model_base_family("gemini-3.1-pro-medium") == "gemini-3.1-pro"

    def test_gemini_31_pro_bare(self):
        assert _model_base_family("gemini-3.1-pro-preview") == "gemini-3.1-pro"

    def test_gemini_3_flash_with_thinking(self):
        assert _model_base_family("gemini-3-flash-low") == "gemini-3-flash"

    def test_gemini_25_pro(self):
        assert _model_base_family("gemini-2.5-pro") == "gemini-2.5-pro"

    def test_gemini_25_flash(self):
        assert _model_base_family("gemini-2.5-flash") == "gemini-2.5-flash"

    def test_claude_model_returns_none(self):
        assert _model_base_family("sonnet") is None

    def test_opus_returns_none(self):
        assert _model_base_family("opus") is None

    def test_unknown_returns_none(self):
        assert _model_base_family("default") is None


class TestEstimateCosts:
    """Tests for estimate_costs."""

    def test_gemini_api_cost(self):
        """1M input + 1M output of gemini-3.1-pro = $2 + $12 = $14."""
        agg = {
            "gemini-api": {
                "input_tokens": 1_000_000,
                "output_tokens": 1_000_000,
                "calls": 5,
                "errors": 0,
                "elapsed_s": 100.0,
                "models": {
                    "gemini-3.1-pro-medium": {
                        "input_tokens": 1_000_000,
                        "output_tokens": 1_000_000,
                        "calls": 5,
                        "errors": 0,
                        "elapsed_s": 100.0,
                    },
                },
            },
        }
        costs = estimate_costs(agg)
        assert costs["total"] == 14.0
        assert costs["by_backend"]["gemini-api"] == 14.0
        assert costs["by_model"]["gemini-3.1-pro-medium"]["input_cost"] == 2.0
        assert costs["by_model"]["gemini-3.1-pro-medium"]["output_cost"] == 12.0

    def test_flash_cost(self):
        """100K input + 200K output of gemini-3-flash = $0.01 + $0.08 = $0.09."""
        agg = {
            "gemini": {
                "input_tokens": 100_000,
                "output_tokens": 200_000,
                "calls": 2,
                "errors": 0,
                "elapsed_s": 50.0,
                "models": {
                    "gemini-3-flash-low": {
                        "input_tokens": 100_000,
                        "output_tokens": 200_000,
                        "calls": 2,
                        "errors": 0,
                        "elapsed_s": 50.0,
                    },
                },
            },
        }
        costs = estimate_costs(agg)
        assert abs(costs["total"] - 0.09) < 0.001

    def test_claude_has_zero_cost(self):
        """Claude calls should not contribute to cost."""
        agg = {
            "claude": {
                "input_tokens": 500_000,
                "output_tokens": 300_000,
                "calls": 10,
                "errors": 0,
                "elapsed_s": 200.0,
                "models": {
                    "sonnet": {
                        "input_tokens": 500_000,
                        "output_tokens": 300_000,
                        "calls": 10,
                        "errors": 0,
                        "elapsed_s": 200.0,
                    },
                },
            },
        }
        costs = estimate_costs(agg)
        assert costs["total"] == 0.0

    def test_mixed_backends(self):
        """Multiple backends with different models."""
        agg = {
            "claude": {
                "input_tokens": 100_000,
                "output_tokens": 50_000,
                "calls": 3,
                "errors": 0,
                "elapsed_s": 30.0,
                "models": {
                    "sonnet": {
                        "input_tokens": 100_000,
                        "output_tokens": 50_000,
                        "calls": 3,
                        "errors": 0,
                        "elapsed_s": 30.0,
                    }
                },
            },
            "gemini-api": {
                "input_tokens": 2_000_000,
                "output_tokens": 500_000,
                "calls": 4,
                "errors": 0,
                "elapsed_s": 120.0,
                "models": {
                    "gemini-2.5-pro": {
                        "input_tokens": 1_000_000,
                        "output_tokens": 200_000,
                        "calls": 2,
                        "errors": 0,
                        "elapsed_s": 60.0,
                    },
                    "gemini-2.5-flash": {
                        "input_tokens": 1_000_000,
                        "output_tokens": 300_000,
                        "calls": 2,
                        "errors": 0,
                        "elapsed_s": 60.0,
                    },
                },
            },
        }
        costs = estimate_costs(agg)
        # gemini-2.5-pro: 1M * $1.25/M + 200K * $10/M = $1.25 + $2.00 = $3.25
        # gemini-2.5-flash: 1M * $0.15/M + 300K * $0.60/M = $0.15 + $0.18 = $0.33
        assert abs(costs["by_model"]["gemini-2.5-pro"]["total"] - 3.25) < 0.001
        assert abs(costs["by_model"]["gemini-2.5-flash"]["total"] - 0.33) < 0.001
        assert abs(costs["total"] - 3.58) < 0.001
        assert costs["by_backend"]["claude"] == 0.0

    def test_empty_agg(self):
        costs = estimate_costs({})
        assert costs["total"] == 0.0
        assert costs["by_model"] == {}
        assert costs["by_backend"] == {}


class TestEstimateRunCost:
    """Tests for estimate_run_cost."""

    def test_single_run_cost(self):
        run = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry(
                    "gemini-api", "gemini-3.1-pro-medium", 30.0, True, 300, 1_000_000, 100_000
                ),
                LogCallEntry("claude", "sonnet", 10.0, True, 100, 50_000, 20_000),
            ],
        )
        cost = estimate_run_cost(run)
        # gemini-3.1-pro: 1M * $2/M + 100K * $12/M = $2.00 + $1.20 = $3.20
        # claude: $0 (subscription)
        assert abs(cost - 3.20) < 0.001

    def test_run_with_no_gemini(self):
        run = RunLog(
            thread_id="t1",
            started_at="2026-03-13",
            log_path="/tmp/t1.log",
            calls=[
                LogCallEntry("claude", "opus", 20.0, True, 200, 100_000, 50_000),
            ],
        )
        assert estimate_run_cost(run) == 0.0

    def test_empty_run(self):
        run = RunLog(thread_id="t1", started_at="2026-03-13", log_path="/tmp/t1.log", calls=[])
        assert estimate_run_cost(run) == 0.0


class TestReadAllStatusFiltersDeadPid:
    """Regression tests for TASK-0 — orphaned runs must not appear in aido status.

    TASK-0 T-03: run status lives in the aido.run_status row (detail JSONB), not
    ~/.aido/status/*.json. These run on the hermetic SQLite engine each test gets.
    """

    def test_read_all_status_filters_dead_pid(self):
        """A run whose owning PID is dead must be excluded."""
        from aido.cli_backends import read_all_status
        from aido.run_status_store import write_status

        write_status(
            {
                "graph_type": "research",
                "thread_id": "dead0001",
                "pid": 99999999,  # almost certainly not an existing process
                "started_at": 1000.0,
            }
        )

        assert read_all_status() == []

    def test_read_all_status_includes_live_pid(self):
        """A run owned by a live PID (this test process) must be included."""
        from aido.cli_backends import read_all_status
        from aido.run_status_store import write_status

        write_status(
            {
                "graph_type": "research",
                "thread_id": "live0001",
                "pid": os.getpid(),
                "started_at": 2000.0,
            }
        )

        results = read_all_status()
        assert len(results) == 1
        assert results[0]["thread_id"] == "live0001"
        assert results[0]["pid"] == os.getpid()

    def test_read_all_status_includes_entry_without_pid(self):
        """A run row without a pid field must still be included (backward compat)."""
        from aido.cli_backends import read_all_status
        from aido.run_status_store import write_status

        write_status(
            {
                "graph_type": "research",
                "thread_id": "legacy01",
                "started_at": 3000.0,
            }
        )

        results = read_all_status()
        assert len(results) == 1
        assert results[0]["thread_id"] == "legacy01"


class TestIsPidAlive:
    """Tests for _is_pid_alive — must correctly classify dead/live/permission-denied PIDs."""

    def test_live_pid_returns_true(self):
        from aido.cli_backends import _is_pid_alive

        assert _is_pid_alive(os.getpid()) is True

    def test_dead_pid_returns_false(self):
        from aido.cli_backends import _is_pid_alive

        assert _is_pid_alive(99999999) is False

    def test_permission_error_returns_true(self):
        """PermissionError means the process exists but we can't signal it — treat as alive."""
        from aido.cli_backends import _is_pid_alive

        with patch("aido.cli_backends.os.kill", side_effect=PermissionError("not permitted")):
            assert _is_pid_alive(1) is True


class TestProgressTrackerIncludesPid:
    """ProgressTracker.to_dict must include the owning pid so readers can filter orphans."""

    def test_to_dict_includes_current_pid(self):
        from aido.cli_backends import ProgressTracker

        tracker = ProgressTracker(graph_type="research", thread_id="t-pid-1")
        data = tracker.to_dict()

        assert data["pid"] == os.getpid()


class TestCmdPruneOrphanedStatusFiles:
    """TASK-0 — prune must clean up runs whose owning PID is dead.

    TASK-0 T-03: prune now marks orphaned aido.run_status rows (status='running',
    dead PID) as 'failed' — the row is kept for history — instead of deleting a
    status file. Runs on the hermetic SQLite engine each test gets.
    """

    def _write_run(self, thread_id: str, pid: int | None) -> None:
        from aido.run_status_store import write_status

        detail = {"graph_type": "research", "thread_id": thread_id, "started_at": 1000.0}
        if pid is not None:
            detail["pid"] = pid
        write_status(detail)

    def test_prune_marks_orphaned_runs_failed(self, capsys):
        """A dead-PID running row is marked failed; a live one is untouched."""
        from aido.cli import _prune_orphaned_status_files
        from aido.run_status_store import read_running

        self._write_run("dead0001", pid=99999999)
        self._write_run("live0001", pid=os.getpid())

        _prune_orphaned_status_files(dry_run=False)

        # Only the live run remains 'running'; the dead one was marked failed.
        running = {r["thread_id"] for r in read_running()}
        assert "live0001" in running
        assert "dead0001" not in running
        assert "Pruned 1 orphaned status files" in capsys.readouterr().out

    def test_prune_dry_run_does_not_mutate(self, capsys):
        """dry_run=True lists orphans without changing their status."""
        from aido.cli import _prune_orphaned_status_files
        from aido.run_status_store import find_orphaned

        self._write_run("dead0001", pid=99999999)

        _prune_orphaned_status_files(dry_run=True)

        assert find_orphaned() == ["dead0001"]  # still orphaned (unchanged)
        assert "Would prune 1 orphaned status files (dry run)" in capsys.readouterr().out

    def test_prune_reports_no_orphans_when_all_alive(self, capsys):
        from aido.cli import _prune_orphaned_status_files

        self._write_run("live0001", pid=os.getpid())

        _prune_orphaned_status_files(dry_run=False)

        assert "No orphaned status files" in capsys.readouterr().out
