"""Regression coverage for the read-only ``aido auto-flow queue`` command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from aido.aido_config import AiHarnessSource
from aido.cli import main
from aido.cmd_auto_flow import cmd_auto_flow_queue


def _write_helper(tmp_path: Path, body: str) -> AiHarnessSource:
    script = tmp_path / "scripts" / "bd_work_view.py"
    script.parent.mkdir()
    script.write_text(body, encoding="utf-8")
    return AiHarnessSource("working-tree", tmp_path, None, explicit=True)


def test_queue_renders_hand_checked_buckets_from_fixture_store(
    tmp_path, monkeypatch, capsys
) -> None:
    """The command renders the authoritative fixture projection without local bucketing."""
    fixture_view = {
        "buckets": {
            "Ready": [{"id": "TASK-0"}],
            "Pre-approved": [{"id": "TASK-0"}],
            "Executing": [{"id": "TASK-0", "metadata": {"flow_run_id": "run-1"}}],
            "Awaiting-review": [{"id": "TASK-0"}],
            "UAT": [{"id": "TASK-0"}],
        },
        "unbucketed": [{"id": "TASK-0", "failing_check": "dependency-readiness"}],
    }
    source = _write_helper(tmp_path, f"import json\nprint(json.dumps({fixture_view!r}))\n")
    monkeypatch.setattr("aido.cmd_auto_flow.load_ai_harness_source", lambda: source)

    assert cmd_auto_flow_queue(argparse.Namespace()) == 0

    payload = json.loads(capsys.readouterr().out)
    assert {
        bucket: [item["id"] for item in items] for bucket, items in payload["buckets"].items()
    } == {
        "Ready": ["TASK-0"],
        "Pre-approved": ["TASK-0"],
        "Executing": ["TASK-0"],
        "Awaiting-review": ["TASK-0"],
        "UAT": ["TASK-0"],
    }
    assert [item["id"] for item in payload["unbucketed"]] == ["TASK-0"]


def test_queue_fails_closed_when_helper_cannot_be_located(tmp_path, monkeypatch, capsys) -> None:
    source = AiHarnessSource("working-tree", tmp_path, None, explicit=True)
    monkeypatch.setattr("aido.cmd_auto_flow.load_ai_harness_source", lambda: source)

    assert cmd_auto_flow_queue(argparse.Namespace()) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "helper is unavailable" in captured.err


def test_queue_fails_closed_when_helper_exits_nonzero(tmp_path, monkeypatch, capsys) -> None:
    source = _write_helper(
        tmp_path,
        "import sys\nprint('bd store unavailable', file=sys.stderr)\nraise SystemExit(4)\n",
    )
    monkeypatch.setattr("aido.cmd_auto_flow.load_ai_harness_source", lambda: source)

    assert cmd_auto_flow_queue(argparse.Namespace()) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "exited 4" in captured.err
    assert "bd store unavailable" in captured.err


def test_queue_fails_closed_when_helper_returns_unparseable_json(
    tmp_path, monkeypatch, capsys
) -> None:
    source = _write_helper(tmp_path, "print('not JSON')\n")
    monkeypatch.setattr("aido.cmd_auto_flow.load_ai_harness_source", lambda: source)

    assert cmd_auto_flow_queue(argparse.Namespace()) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "invalid JSON" in captured.err


def test_auto_flow_queue_is_registered_under_the_approved_command_name(monkeypatch) -> None:
    with patch("aido.cmd_auto_flow.cmd_auto_flow_queue") as handler:
        monkeypatch.setattr("sys.argv", ["aido", "auto-flow", "queue"])
        main()

    handler.assert_called_once()
