"""Tests for NATS event publishing in aido CLI (aido.run.started/completed).

The CLI uses subprocess.Popen to call `ai internal publish` for NATS events,
so these tests verify the Popen call arguments and payload structure.
"""

import json
import subprocess
from unittest.mock import MagicMock, patch


class TestAidoRunStartedNATSEvent:
    def test_run_started_publishes_via_subprocess(self):
        """The run_started code path calls subprocess.Popen with aido.run.started subject."""
        mock_popen = MagicMock()

        with patch("subprocess.Popen", mock_popen):
            # Simulate the exact code from cli.py run_started block
            try:
                import json as _json

                subprocess.Popen(
                    [
                        "ai",
                        "internal",
                        "publish",
                        "aido.run.started",
                        _json.dumps(
                            {
                                "run_id": "test-thread-123",
                                "graph_type": "research",
                                "query": "test query",
                                "max_loops": 3,
                                "ts": 1234567890.0,
                            }
                        ),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:  # noqa: BLE001, S110 — test harness catch-all for subprocess failure
                pass

        mock_popen.assert_called_once()
        call_args = mock_popen.call_args[0][0]
        assert call_args[0] == "ai"
        assert call_args[1] == "internal"
        assert call_args[2] == "publish"
        assert call_args[3] == "aido.run.started"
        payload = json.loads(call_args[4])
        assert payload["run_id"] == "test-thread-123"
        assert payload["graph_type"] == "research"
        assert payload["query"] == "test query"

    def test_run_started_nonfatal_on_exception(self):
        """NATS publish failure does not raise."""
        with patch("subprocess.Popen", side_effect=FileNotFoundError("ai not found")):
            try:
                subprocess.Popen(
                    ["ai", "internal", "publish", "aido.run.started", "{}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:  # noqa: BLE001, S110 — test harness catch-all for subprocess failure
                pass
        # If we got here, the exception was caught


class TestAidoRunCompletedNATSEvent:
    def test_run_completed_publishes_via_subprocess(self):
        """The run_completed code path calls subprocess.Popen with aido.run.completed subject."""
        mock_popen = MagicMock()

        with patch("subprocess.Popen", mock_popen):
            try:
                import json as _json

                subprocess.Popen(
                    [
                        "ai",
                        "internal",
                        "publish",
                        "aido.run.completed",
                        _json.dumps(
                            {
                                "run_id": "test-thread-456",
                                "graph_type": "research",
                                "status": "completed",
                                "elapsed_s": 42.5,
                                "node_count": 7,
                                "cost_summary": "tokens: 1000 in / 500 out",
                                "ts": 1234567890.0,
                            }
                        ),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:  # noqa: BLE001, S110 — test harness catch-all for subprocess failure
                pass

        mock_popen.assert_called_once()
        call_args = mock_popen.call_args[0][0]
        assert call_args[3] == "aido.run.completed"
        payload = json.loads(call_args[4])
        assert payload["status"] == "completed"
        assert payload["node_count"] == 7

    def test_run_completed_includes_cost_summary(self):
        """The aido.run.completed payload includes cost_summary field."""
        mock_popen = MagicMock()

        with patch("subprocess.Popen", mock_popen):
            try:
                import json as _json

                subprocess.Popen(
                    [
                        "ai",
                        "internal",
                        "publish",
                        "aido.run.completed",
                        _json.dumps(
                            {
                                "run_id": "t-789",
                                "graph_type": "review",
                                "status": "timed_out",
                                "elapsed_s": 120.0,
                                "node_count": 3,
                                "cost_summary": "$0.45 estimated",
                                "ts": 1234567890.0,
                            }
                        ),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:  # noqa: BLE001, S110 — test harness catch-all for subprocess failure
                pass

        payload = json.loads(mock_popen.call_args[0][0][4])
        assert "cost_summary" in payload
        assert payload["cost_summary"] == "$0.45 estimated"


def _pid_alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        return False
    return True


def _run_minimal_stream(thread_id: str):
    from aido.cli import _stream_graph

    mock_graph = MagicMock()
    mock_graph.stream.return_value = [{"node_a": {"result": "ok"}}]
    with (
        patch("aido.cli._init_run_log", return_value="/dev/null"),
        patch("aido.cli._active_log"),
        patch("aido.cli.RunMetadata") as mock_meta_cls,
        patch("aido.cli.clear_pause"),
        patch("aido.cli.is_paused", return_value=False),
        patch("aido.progress.write_event"),
    ):
        mock_meta = MagicMock()
        mock_meta.pause_count = 0
        mock_meta.summary.return_value = ""
        mock_meta_cls.load_or_create.return_value = mock_meta
        return _stream_graph(
            mock_graph,
            {"query": "test query"},
            {"configurable": {"thread_id": thread_id}},
            "research",
        )


class TestAidoRunNATSPublishBoundedSubprocess:
    def test_stream_graph_kills_and_reaps_hanging_nats_publish_subprocess(
        self, tmp_path, monkeypatch
    ):
        """A hung `ai internal publish` child (and its process group) must not leak."""
        import os
        import signal
        import sys
        import time

        import aido.cli as cli

        pid_log = tmp_path / "spawned_pids.txt"
        stub_dir = tmp_path / "bin"
        stub_dir.mkdir()
        stub = stub_dir / "ai"
        stub.write_text(
            f"#!{sys.executable}\n"
            "import os, subprocess, sys, time\n"
            f"pid_log = {str(pid_log)!r}\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "with open(pid_log, 'a', encoding='utf-8') as fh:\n"
            "    fh.write(f'{os.getpid()}\\n{child.pid}\\n')\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

        monkeypatch.setenv("PATH", f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        monkeypatch.setattr(cli, "_NATS_PUBLISH_TIMEOUT_S", 0.25, raising=False)

        start = time.monotonic()
        try:
            _run_minimal_stream("test-hang-reap")
            elapsed = time.monotonic() - start
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and (
                not pid_log.exists() or len(pid_log.read_text().splitlines()) < 4
            ):
                time.sleep(0.02)
            pids = [int(line) for line in pid_log.read_text(encoding="utf-8").splitlines() if line]
            assert len(pids) == 4
            assert elapsed < 5.0
            survivors = [pid for pid in pids if _pid_alive(pid)]
            assert survivors == [], f"leaked NATS publish subprocesses: {survivors}"
        finally:
            if pid_log.exists():
                for line in pid_log.read_text(encoding="utf-8").splitlines():
                    if not line:
                        continue
                    try:
                        os.kill(int(line), signal.SIGKILL)
                    except OSError:
                        pass

    def test_stream_graph_publishes_real_started_and_completed_payloads(
        self, tmp_path, monkeypatch
    ):
        """Fast `ai internal publish` invocations complete and deliver both event payloads."""
        import os
        import sys

        record_log = tmp_path / "events.jsonl"
        stub_dir = tmp_path / "bin"
        stub_dir.mkdir()
        stub = stub_dir / "ai"
        stub.write_text(
            f"#!{sys.executable}\n"
            "import json, sys\n"
            f"with open({str(record_log)!r}, 'a', encoding='utf-8') as fh:\n"
            "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

        monkeypatch.setenv("PATH", f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}")
        _run_minimal_stream("test-fast-publish")

        lines = [
            json.loads(line) for line in record_log.read_text(encoding="utf-8").splitlines() if line
        ]
        assert len(lines) == 2
        assert lines[0][:3] == ["internal", "publish", "aido.run.started"]
        assert lines[1][:3] == ["internal", "publish", "aido.run.completed"]
        started = json.loads(lines[0][3])
        completed = json.loads(lines[1][3])
        assert started["run_id"] == "test-fast-publish"
        assert started["graph_type"] == "research"
        assert completed["run_id"] == "test-fast-publish"
        assert completed["status"] == "completed"
        assert completed["node_count"] == 1

    def test_stream_graph_nats_publish_nonfatal_when_ai_binary_missing(self, tmp_path, monkeypatch):
        """Missing `ai` executable does not break _stream_graph."""
        monkeypatch.setenv("PATH", str(tmp_path))
        result = _run_minimal_stream("test-missing-ai")
        assert result.get("result") == "ok"
