"""Tests for tracking/cc_usage module — CC JSONL event ingest."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from aido.tracking.cc_usage import (
    _cc_session_id_from_path,
    _load_cursor,
    _save_cursor,
    _scan_jsonl_events,
    push_cc_events_async,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, lines: list) -> None:
    path.write_text("\n".join(json.dumps(item) for item in lines) + "\n")


# ---------------------------------------------------------------------------
# _load_cursor / _save_cursor
# ---------------------------------------------------------------------------


class TestCursorIO:
    def test_load_missing_returns_empty(self, tmp_path):
        cursor_path = tmp_path / "cc-usage.cursor"
        with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
            result = _load_cursor()
        assert result == {}

    def test_save_then_load_roundtrip(self, tmp_path):
        cursor_path = tmp_path / "cc-usage.cursor"
        data = {"/some/file.jsonl": 1234}
        with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
            _save_cursor(data)
            result = _load_cursor()
        assert result == data

    def test_save_creates_parent_dir(self, tmp_path):
        cursor_path = tmp_path / "nested" / "dir" / "cc-usage.cursor"
        with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
            _save_cursor({"x": 0})
        assert cursor_path.exists()

    def test_load_corrupt_json_returns_empty(self, tmp_path):
        cursor_path = tmp_path / "cc-usage.cursor"
        cursor_path.write_text("not json {")
        with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
            result = _load_cursor()
        assert result == {}

    def test_save_is_atomic_via_tmp(self, tmp_path):
        """Save uses .tmp then replaces — verify no .tmp file left behind."""
        cursor_path = tmp_path / "cc-usage.cursor"
        with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
            _save_cursor({"k": 99})
        assert cursor_path.exists()
        assert not cursor_path.with_suffix(".tmp").exists()


# ---------------------------------------------------------------------------
# _scan_jsonl_events
# ---------------------------------------------------------------------------


class TestScanJsonlEvents:
    def test_reads_all_lines_from_offset_zero(self, tmp_path):
        f = tmp_path / "session.jsonl"
        write_jsonl(f, [{"type": "message", "id": "1"}, {"type": "tool_use", "id": "2"}])

        events, new_offset = _scan_jsonl_events(f, 0, None)

        assert len(events) == 2
        assert events[0]["id"] == "1"
        assert new_offset > 0

    def test_reads_only_new_lines_after_offset(self, tmp_path):
        f = tmp_path / "session.jsonl"
        first_line = json.dumps({"id": "1"}) + "\n"
        f.write_bytes(first_line.encode())
        first_size = len(first_line.encode())

        second_line = json.dumps({"id": "2"}) + "\n"
        with f.open("ab") as fh:
            fh.write(second_line.encode())

        events, new_offset = _scan_jsonl_events(f, first_size, None)

        assert len(events) == 1
        assert events[0]["id"] == "2"

    def test_skips_non_dict_lines(self, tmp_path):
        f = tmp_path / "session.jsonl"
        f.write_text('"just a string"\n{"valid": true}\n[1,2,3]\n')

        events, _ = _scan_jsonl_events(f, 0, None)

        assert len(events) == 1
        assert events[0]["valid"] is True

    def test_annotates_aido_run_id(self, tmp_path):
        f = tmp_path / "session.jsonl"
        write_jsonl(f, [{"id": "x"}])

        events, _ = _scan_jsonl_events(f, 0, "run-abc")

        assert events[0]["aido_run_id"] == "run-abc"

    def test_missing_file_returns_empty_same_offset(self, tmp_path):
        f = tmp_path / "nonexistent.jsonl"
        events, new_offset = _scan_jsonl_events(f, 42, None)
        assert events == []
        assert new_offset == 42

    def test_skips_invalid_json_lines(self, tmp_path):
        f = tmp_path / "session.jsonl"
        f.write_text('{"ok": 1}\nNOT JSON\n{"ok": 2}\n')

        events, _ = _scan_jsonl_events(f, 0, None)

        assert len(events) == 2


# ---------------------------------------------------------------------------
# _cc_session_id_from_path
# ---------------------------------------------------------------------------


class TestCcSessionIdFromPath:
    def test_returns_stem(self):
        p = Path("/home/user/.claude/projects/abc-123/session-uuid.jsonl")
        assert _cc_session_id_from_path(p) == "session-uuid"


# ---------------------------------------------------------------------------
# push_cc_events_async
# ---------------------------------------------------------------------------


class TestPushCcEventsAsync:
    def test_returns_zero_without_env(self, tmp_path):
        with patch.dict("os.environ", {}, clear=True):
            import os

            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("AIDO_PLATFORM_API_URL", "AIDO_PLATFORM_API_KEY")
            }
            with patch.dict("os.environ", env, clear=True):
                result = push_cc_events_async()
        assert result == 0

    def test_returns_zero_when_projects_dir_missing(self, tmp_path):
        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "no_projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", tmp_path / "cursor"):
                    result = push_cc_events_async()
        assert result == 0

    def test_posts_events_and_advances_cursor(self, tmp_path):
        projects_dir = tmp_path / "projects" / "proj-a"
        projects_dir.mkdir(parents=True)
        jsonl = projects_dir / "session-1.jsonl"
        write_jsonl(jsonl, [{"type": "message"}, {"type": "tool_use"}])

        cursor_path = tmp_path / "cursor"

        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
                    with patch("httpx.post", return_value=mock_resp):
                        count = push_cc_events_async(aido_run_id="run-1")

        assert count == 2
        # Cursor should be saved
        assert cursor_path.exists()
        cursor = json.loads(cursor_path.read_text())
        assert str(jsonl) in cursor
        assert cursor[str(jsonl)] > 0

    def test_does_not_advance_cursor_on_server_error(self, tmp_path):
        projects_dir = tmp_path / "projects" / "proj-a"
        projects_dir.mkdir(parents=True)
        jsonl = projects_dir / "session-1.jsonl"
        write_jsonl(jsonl, [{"type": "message"}])

        cursor_path = tmp_path / "cursor"
        cursor_path.write_text("{}")

        mock_resp = MagicMock()
        mock_resp.status_code = 500

        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
                    with patch("httpx.post", return_value=mock_resp):
                        count = push_cc_events_async()

        assert count == 0
        # Cursor should not advance — still empty
        cursor = json.loads(cursor_path.read_text())
        assert cursor.get(str(jsonl), 0) == 0

    def test_idempotent_second_call_posts_zero(self, tmp_path):
        projects_dir = tmp_path / "projects" / "proj-a"
        projects_dir.mkdir(parents=True)
        jsonl = projects_dir / "session-1.jsonl"
        write_jsonl(jsonl, [{"type": "message"}])

        cursor_path = tmp_path / "cursor"

        mock_resp = MagicMock()
        mock_resp.status_code = 200

        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
                    with patch("httpx.post", return_value=mock_resp):
                        first = push_cc_events_async()
                        second = push_cc_events_async()

        assert first == 1
        assert second == 0

    def test_annotates_cc_session_id_on_events(self, tmp_path):
        projects_dir = tmp_path / "projects" / "proj-a"
        projects_dir.mkdir(parents=True)
        jsonl = projects_dir / "my-session-uuid.jsonl"
        write_jsonl(jsonl, [{"type": "message"}])

        cursor_path = tmp_path / "cursor"
        captured_payload = {}

        def capture_post(url, json, headers, timeout):
            captured_payload.update(json)
            resp = MagicMock()
            resp.status_code = 200
            return resp

        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
                    with patch("httpx.post", side_effect=capture_post):
                        push_cc_events_async()

        events = captured_payload.get("events", [])
        assert len(events) == 1
        assert events[0]["cc_session_id"] == "my-session-uuid"

    def test_handles_post_exception_gracefully(self, tmp_path):
        projects_dir = tmp_path / "projects" / "proj-a"
        projects_dir.mkdir(parents=True)
        jsonl = projects_dir / "session-1.jsonl"
        write_jsonl(jsonl, [{"type": "message"}])

        cursor_path = tmp_path / "cursor"

        with patch.dict(
            "os.environ", {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "k"}
        ):
            with patch("aido.tracking.cc_usage._PROJECTS_DIR", tmp_path / "projects"):
                with patch("aido.tracking.cc_usage._CURSOR_PATH", cursor_path):
                    with patch("httpx.post", side_effect=Exception("network error")):
                        count = push_cc_events_async()

        assert count == 0
