"""Tests for the `aido validate-backends` command (TASK-0 T-06 / OQ3)."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from aido.cmd_validate_backends import (
    _all_backends,
    _probe,
    backend_configured,
    cmd_validate_backends,
)


class TestAllBackends:
    def test_includes_vertex_and_foundry(self):
        names = _all_backends()
        assert "vertex" in names
        assert "foundry" in names

    def test_sorted(self):
        names = _all_backends()
        assert names == sorted(names)


class TestBackendConfigured:
    def test_vertex_configured_with_project(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "p")
        assert backend_configured("vertex") is True

    def test_vertex_not_configured_without_project(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        assert backend_configured("vertex") is False

    def test_foundry_requires_key_and_url(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        assert backend_configured("foundry") is False
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        assert backend_configured("foundry") is True

    def test_unknown_backend_false(self):
        assert backend_configured("skynet") is False


class TestProbe:
    def test_probe_success_returns_text(self):
        backend = MagicMock()
        resp = MagicMock()
        resp.content = [MagicMock(type="text", text="ok")]
        backend.create.return_value = resp
        ok, detail = _probe(backend, "claude-haiku-4-5")
        assert ok is True
        assert "ok" in detail

    def test_probe_failure_returns_error(self):
        backend = MagicMock()
        backend.create.side_effect = RuntimeError("403 model_access_denied")
        ok, detail = _probe(backend, "claude-opus-4-8")
        assert ok is False
        assert "403" in detail


class TestCmdValidateBackendsOffline:
    def test_offline_prints_matrix_and_does_not_probe(self, monkeypatch, capsys):
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY_1", raising=False)
        monkeypatch.delenv("ANTHROPIC_FOUNDRY_BASE_URL", raising=False)
        with patch("aido.cmd_validate_backends._make_probe_backend") as mock_make:
            cmd_validate_backends(argparse.Namespace(live=False))
        mock_make.assert_not_called()
        out = capsys.readouterr().out
        assert "Model → backend registry" in out
        assert "claude-opus-4-8" in out
        assert "Run with --live" in out


class TestCmdValidateBackendsLive:
    def test_live_clean_no_systemexit(self, monkeypatch, capsys):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)

        good = MagicMock()
        resp = MagicMock()
        resp.content = [MagicMock(type="text", text="ok")]
        good.create.return_value = resp

        with patch("aido.cmd_validate_backends._make_probe_backend", return_value=good):
            cmd_validate_backends(argparse.Namespace(live=True))
        out = capsys.readouterr().out
        assert "No drift" in out

    def test_live_drift_raises_systemexit(self, monkeypatch, capsys):
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY_1", "fk")
        monkeypatch.setenv("ANTHROPIC_FOUNDRY_BASE_URL", "https://gw.example")
        monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT_ID", raising=False)

        bad = MagicMock()
        bad.create.side_effect = RuntimeError("model_access_denied")

        with patch("aido.cmd_validate_backends._make_probe_backend", return_value=bad):
            with pytest.raises(SystemExit):
                cmd_validate_backends(argparse.Namespace(live=True))
        out = capsys.readouterr().out
        assert "DRIFT" in out
