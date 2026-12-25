"""Tests for the cmd_editor CLI entry point."""

from __future__ import annotations

import argparse
from unittest.mock import patch


def _make_args(doc_path=None, port=8000):
    return argparse.Namespace(doc_path=doc_path, port=port)


class TestCmdEditorBrowserOpen:
    def test_opens_to_root_when_no_doc_path(self):
        with patch("webbrowser.open") as mock_open, patch("uvicorn.run"):
            from aido.cli import cmd_editor

            cmd_editor(_make_args())
        mock_open.assert_called_once_with("http://localhost:8000")

    def test_opens_to_doc_path_when_provided(self):
        with patch("webbrowser.open") as mock_open, patch("uvicorn.run"):
            from aido.cli import cmd_editor

            cmd_editor(_make_args(doc_path="docs/designs/foo.md"))
        mock_open.assert_called_once_with("http://localhost:8000/docs/docs/designs/foo.md")

    def test_custom_port_reflected_in_url(self):
        with patch("webbrowser.open") as mock_open, patch("uvicorn.run"):
            from aido.cli import cmd_editor

            cmd_editor(_make_args(port=9000))
        mock_open.assert_called_once_with("http://localhost:9000")


class TestCmdEditorUvicorn:
    def test_uvicorn_run_called_with_app_string(self):
        with patch("webbrowser.open"), patch("uvicorn.run") as mock_run:
            from aido.cli import cmd_editor

            cmd_editor(_make_args())
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == "aido.editor.server:app"

    def test_uvicorn_run_uses_correct_port(self):
        with patch("webbrowser.open"), patch("uvicorn.run") as mock_run:
            from aido.cli import cmd_editor

            cmd_editor(_make_args(port=9001))
        _, kwargs = mock_run.call_args
        assert kwargs["port"] == 9001

    def test_uvicorn_run_host_is_localhost(self):
        with patch("webbrowser.open"), patch("uvicorn.run") as mock_run:
            from aido.cli import cmd_editor

            cmd_editor(_make_args())
        _, kwargs = mock_run.call_args
        assert kwargs["host"] == "localhost"

    def test_no_aido_editor_doc_env_var_set(self, monkeypatch):
        """AIDO_EDITOR_DOC dead code was removed; env var must not be set by cmd_editor."""
        import os

        monkeypatch.delenv("AIDO_EDITOR_DOC", raising=False)
        with patch("webbrowser.open"), patch("uvicorn.run"):
            from aido.cli import cmd_editor

            cmd_editor(_make_args(doc_path="docs/foo.md"))
        assert "AIDO_EDITOR_DOC" not in os.environ
