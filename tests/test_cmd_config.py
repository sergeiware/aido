"""Regression coverage for backend metadata inspection."""

from __future__ import annotations

import argparse
from unittest.mock import patch

import pytest

from aido.cmd_config import cmd_config_explain


@pytest.mark.parametrize(
    ("backend_name", "expected_name"),
    [("api", "_APIBackend"), ("vertex", "_VertexBackend")],
)
def test_config_explain_reads_billable_backend_metadata_without_constructing_a_client(
    backend_name: str, expected_name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with (
        patch("anthropic.Anthropic") as api_client,
        patch("anthropic.AnthropicVertex") as vertex_client,
    ):
        cmd_config_explain(argparse.Namespace(backend=backend_name, model="sonnet"))

    output = capsys.readouterr().out
    assert f"Backend: {expected_name}" in output
    assert "Capabilities:" in output
    api_client.assert_not_called()
    vertex_client.assert_not_called()
