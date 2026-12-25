"""Tests for S2Client timeout and error handling."""

import threading
from unittest.mock import MagicMock, patch

from aido.citation_validator.s2_client import PaperMeta, S2Client, SnippetResult


def _make_client() -> S2Client:
    with patch("aido.citation_validator.s2_client.SemanticScholar"):
        client = S2Client()
    # The wrapper's production rate limit is not under test here.
    client._delay = 0
    return client


def _wait_for_release(release: threading.Event) -> None:
    """Block a worker until the test has observed the timeout, then release it."""
    release.wait()


class TestCallWithTimeout:
    def test_returns_result_when_fn_completes(self):
        client = _make_client()
        result = client._call_with_timeout(lambda: "ok")
        assert result == "ok"

    def test_returns_none_when_fn_times_out(self, monkeypatch):
        monkeypatch.setattr("aido.citation_validator.s2_client._CALL_TIMEOUT", 0.1)
        client = _make_client()
        release = threading.Event()
        try:
            result = client._call_with_timeout(lambda: _wait_for_release(release))
            assert result is None
        finally:
            release.set()
            client.close()

    def test_returns_none_on_exception(self):
        client = _make_client()
        result = client._call_with_timeout(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert result is None

    def test_returns_none_on_connection_refused(self):
        client = _make_client()
        result = client._call_with_timeout(
            lambda: (_ for _ in ()).throw(ConnectionRefusedError("429"))
        )
        assert result is None


class TestSearchSnippet:
    def test_returns_found_false_on_timeout(self, monkeypatch):
        monkeypatch.setattr("aido.citation_validator.s2_client._CALL_TIMEOUT", 0.1)
        client = _make_client()
        release = threading.Event()
        client._sch.search_snippet = MagicMock(side_effect=lambda **_: _wait_for_release(release))
        try:
            result = client.search_snippet("some claim", "2301.00001")
            assert isinstance(result, SnippetResult)
            assert result.found is False
        finally:
            release.set()
            client.close()

    def test_returns_found_false_when_sdk_returns_none(self):
        client = _make_client()
        client._sch.search_snippet = MagicMock(return_value=None)
        result = client.search_snippet("claim", "2301.00001")
        assert result.found is False

    def test_extracts_snippets_from_result(self):
        snippet = MagicMock()
        snippet.text = "relevant text"
        client = _make_client()
        client._sch.search_snippet = MagicMock(return_value=[snippet])
        result = client.search_snippet("claim", "2301.00001")
        assert result.found is True
        assert "relevant text" in result.snippets

    def test_blocked_flag_set_on_403(self):
        # TASK-0 T-5: a 403/rate-limit must surface as blocked=True, not a
        # silent miss, so the caller falls back to CrossRef/body-text.
        client = _make_client()
        client._sch.search_snippet = MagicMock(
            side_effect=lambda **_: (_ for _ in ()).throw(Exception("403 Forbidden"))
        )
        result = client.search_snippet("claim", "2301.00001")
        assert result.found is False
        assert result.blocked is True

    def test_genuine_empty_miss_is_not_blocked(self):
        client = _make_client()
        client._sch.search_snippet = MagicMock(return_value=[])
        result = client.search_snippet("claim", "2301.00001")
        assert result.found is False
        assert result.blocked is False


class TestGetPaper:
    def test_returns_not_found_on_timeout(self, monkeypatch):
        monkeypatch.setattr("aido.citation_validator.s2_client._CALL_TIMEOUT", 0.1)
        client = _make_client()
        release = threading.Event()
        client._sch.get_paper = MagicMock(side_effect=lambda *_, **__: _wait_for_release(release))
        try:
            result = client.get_paper("2301.00001")
            assert isinstance(result, PaperMeta)
            assert result.found is False
        finally:
            release.set()
            client.close()

    def test_returns_not_found_when_sdk_returns_none(self):
        client = _make_client()
        client._sch.get_paper = MagicMock(return_value=None)
        result = client.get_paper("2301.00001")
        assert result.found is False


class TestExecutorLifecycle:
    def test_close_shuts_down_executor(self):
        client = _make_client()
        assert not client._executor._shutdown
        client.close()
        assert client._executor._shutdown

    def test_close_is_idempotent(self):
        client = _make_client()
        client.close()
        # Second close should not raise
        client.close()
        assert client._executor._shutdown

    def test_executor_accepts_work_before_close(self):
        client = _make_client()
        result = client._call_with_timeout(lambda: 42)
        assert result == 42
        client.close()
