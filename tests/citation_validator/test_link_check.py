from __future__ import annotations

import sys
from pathlib import Path

import pytest

from aido.citation_validator import cli

FAKE_LYCHEE = """#!{python}
import json, sys
assert "--verbose" in sys.argv
files = sys.argv[sys.argv.index("--") + 1:]
doc = files[0]
print(json.dumps({{
    "total": 3, "excludes": 0,
    "success_map": {{doc: [{{"url": "https://ok.example.org/a"}}]}},
    "redirect_map": {{}},
    "error_map": {{doc: [{{"url": "https://gone.example.org/b", "status": {{"text": "404"}}}}]}},
    "timeout_map": {{doc: [{{"url": "https://slow.example.org/c"}}]}},
    "excluded_map": {{doc: [{{"url": "https://example.com/"}}]}},
}}))
sys.exit(2)
"""


@pytest.fixture
def research(tmp_path: Path) -> Path:
    docs = tmp_path / "myproject" / "docs" / "research"
    docs.mkdir(parents=True)
    (docs / "notes.md").write_text(
        "See [a](https://ok.example.org/a), [b](https://gone.example.org/b) "
        "and [c](https://slow.example.org/c).\n",
        encoding="utf-8",
    )
    return docs


def _run(monkeypatch: pytest.MonkeyPatch, research: Path, bin_dir: Path) -> int:
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "validator",
            "--path",
            str(research),
            "--checkpoint-every",
            "0",
            "--no-llm",
            "--run-id",
            "test-run",
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
        raise SystemExit(0)
    return exit_info.value.code


def _report(research: Path) -> str:
    (md,) = (research / "citation-validation").glob("validation-report_*.md")
    return md.read_text(encoding="utf-8")


def test_given_no_lychee_on_path_when_the_validator_runs_then_the_report_says_no_link_was_checked_and_it_fails(
    monkeypatch: pytest.MonkeyPatch, research: Path, tmp_path: Path
) -> None:
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()

    code = _run(monkeypatch, research, empty_bin)

    report = _report(research)
    assert code == 1
    assert "Dead link check FAILED: lychee not found on PATH" in report
    assert "| 1 | 0 | 0 | 0 | 0 | 0 | 0 |" in report


def test_given_current_lychee_json_when_the_validator_runs_then_the_report_counts_checked_links_and_lists_dead_ones(
    monkeypatch: pytest.MonkeyPatch, research: Path, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    lychee = bin_dir / "lychee"
    lychee.write_text(FAKE_LYCHEE.format(python=sys.executable), encoding="utf-8")
    lychee.chmod(0o755)

    code = _run(monkeypatch, research, bin_dir)

    report = _report(research)
    assert code == 0
    assert "| 1 | 0 | 0 | 0 | 0 | 3 | 2 |" in report
    assert "- https://gone.example.org/b" in report
    assert "- https://slow.example.org/c" in report
    assert "FAILED" not in report
