"""TASK-0 T-05: URL live-validation stamping + Wayback archival fallback (D6/D7)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from aido.research import wayback
from aido.research.wayback import stamp_source_entry, wayback_lookup

_LIVE = {"http_status": 200, "validated_live": True}
_DEAD = {"http_status": 404, "validated_live": False}
_ENTRY = "[^1]: [Threads](https://t/threads). LangSmith Docs."


class TestStampSourceEntry:
    def test_live_url_gets_access_stamp(self):
        out = stamp_source_entry(_ENTRY, _LIVE, today="2026-06-05")
        assert out == f"{_ENTRY} Verified accessible (HTTP 200) 2026-06-05."

    def test_dead_with_snapshot_appends_archive_keeps_original(self):
        wb = {
            "available": True,
            "snapshot_url": "https://web.archive.org/w/2023/x",
            "snapshot_timestamp": "20230615123456",
        }
        out = stamp_source_entry(_ENTRY, _DEAD, today="2026-06-05", wayback=wb)
        assert "https://t/threads" in out  # original retained
        assert "Archived: https://web.archive.org/w/2023/x (2023-06-15)" in out
        assert "[source unreachable (HTTP 404) 2026-06-05]" in out

    def test_dead_without_snapshot_flags_no_online_source(self):
        wb = {"available": False, "snapshot_url": "", "snapshot_timestamp": ""}
        out = stamp_source_entry(_ENTRY, _DEAD, today="2026-06-05", wayback=wb)
        assert "[no online source located]" in out
        assert "https://t/threads" in out  # still present, not dropped

    def test_stamping_is_idempotent(self):
        once = stamp_source_entry(_ENTRY, _LIVE, today="2026-06-05")
        twice = stamp_source_entry(once, _LIVE, today="2026-06-05")
        assert once == twice

    def test_generation_path_uses_passed_record_no_second_fetch(self):
        # The stamp consumes the already-captured live record — it must not call out.
        with patch("aido.research.wayback.wayback_lookup") as wb_mock:
            stamp_source_entry(_ENTRY, _LIVE, today="2026-06-05")
            wb_mock.assert_not_called()


class TestWaybackLookup:
    def test_hit_returns_snapshot(self):
        payload = {
            "archived_snapshots": {
                "closest": {
                    "available": True,
                    "url": "https://web.archive.org/w/x",
                    "timestamp": "20230615",
                }
            }
        }
        client = MagicMock()
        client.get.return_value.json.return_value = payload
        with patch.object(wayback, "httpx", create=True), patch("httpx.Client") as cm:
            cm.return_value.__enter__.return_value = client
            rec = wayback_lookup("https://dead/page")
        assert rec["available"] is True
        assert rec["snapshot_url"] == "https://web.archive.org/w/x"

    def test_miss_returns_unavailable(self):
        client = MagicMock()
        client.get.return_value.json.return_value = {"archived_snapshots": {}}
        with patch("httpx.Client") as cm:
            cm.return_value.__enter__.return_value = client
            rec = wayback_lookup("https://dead/page")
        assert rec["available"] is False

    def test_network_error_is_a_miss_never_raises(self):
        client = MagicMock()
        client.get.side_effect = RuntimeError("boom")
        with patch("httpx.Client") as cm:
            cm.return_value.__enter__.return_value = client
            rec = wayback_lookup("https://dead/page")  # must not raise
        assert rec["available"] is False

    def test_non_http_url_is_a_miss(self):
        assert wayback_lookup("not-a-url")["available"] is False


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
