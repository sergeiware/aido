"""Regression tests for TASK-0: verbatim --prompt-file registration and Temporal Scope rule."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import text as sa_text

from aido.cli import main as cli_main
from aido.db_engine import get_engine, reset_engine
from aido.doc_contract import parse_regions
from aido.graphs_guided_research import _build_generation_prompt, _build_revision_prompt

_HAND_AUTHORED_PROMPT = (
    "**Role identity:** Staff distributed systems researcher.\n\n"
    "**Research questions:**\n"
    "1. How do state-machine agent loops bound retries?\n"
    "   - Include exact backoff formulas.\n"
    "2. Which failure modes require human escalation?\n\n"
    "<grounding_instructions>\n"
    "Temporal scope: primary 2025-2026; pre-2024 background only.\n"
    "Cite every claim with verifiable URLs.\n"
    "</grounding_instructions>\n\n"
    "**Output path:** docs/research/ralph-loop-state-machine.md\n"
    "**Model recommendation:** pro\n"
)


def _extract_region_body(raw: str, region_name: str) -> str:
    regions = parse_regions(raw)
    target = next(r for r in regions if r.name == region_name)
    lines = raw.splitlines(keepends=True)
    body = "".join(lines[target.content_start_line - 1 : target.close_line - 1])
    body = body.removeprefix("\n")
    if body.endswith("\n\n"):
        body = body[:-1]
    return body


def test_build_generation_prompt_does_not_request_separate_temporal_scope_section() -> None:
    prompt = _build_generation_prompt("agent loop architectures", "<template>")

    assert "**## Temporal Scope** section" not in prompt
    assert "4. **## Temporal Scope**" not in prompt
    assert "opening clause" in prompt.lower()
    assert "grounding_instructions" in prompt
    assert "do not add a separate" in prompt.lower()


def test_build_revision_prompt_matches_template_temporal_scope_convention() -> None:
    prompt = _build_revision_prompt("seed", "current", "tighten Q1", "<template>")

    assert (
        "separate `## Temporal Scope` section" in prompt or "separate ## Temporal Scope" in prompt
    )


def test_draft_research_prompt_file_registers_verbatim_in_stub_and_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "aido-test.db"
    monkeypatch.delenv("AIDO_DB_DSN", raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_DATABASE_URL", raising=False)
    monkeypatch.setenv("AIDO_TEST_DB_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("AIDO_PROJECT", "aido")
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("AIDO_SMOKE", raising=False)
    reset_engine()
    try:
        with get_engine().begin() as conn:
            conn.execute(
                sa_text(
                    "CREATE TABLE IF NOT EXISTS research_prompts ("
                    "id TEXT PRIMARY KEY, registry_id TEXT, project TEXT, "
                    "doc_path TEXT, model TEXT, prompt_text TEXT, "
                    "run_date TEXT, config TEXT, created_at TEXT, "
                    "status TEXT, query TEXT)"
                )
            )

        prompt_file = tmp_path / "ralph-loop-prompt.md"
        prompt_file.write_bytes(_HAND_AUTHORED_PROMPT.encode("utf-8"))
        stub_out = tmp_path / "docs" / "research" / "ralph-loop-stub.md"

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "aido",
                "draft",
                "research",
                "--prompt-file",
                str(prompt_file),
                "--output",
                str(stub_out),
            ],
        )

        def _forbid_llm(*_a, **_kw):
            raise AssertionError("LLM backend must not be called for --prompt-file")

        with (
            patch("aido.research.backends.make_backend", side_effect=_forbid_llm),
            patch("aido.graphs_guided_research._commit_stub", return_value=True),
            patch(
                "aido.graphs_prompt_draft._get_next_registry_id",
                return_value="aido-R-901",
            ),
            patch("aido.cli._write_draft_session_file"),
            patch("aido.cli._update_draft_session_status"),
            patch("builtins.input", side_effect=AssertionError("TTY input must not run")),
        ):
            cli_main()

        assert stub_out.is_file()
        stub_raw = stub_out.read_text(encoding="utf-8")
        draft_region_text = _extract_region_body(stub_raw, "prompt_draft")
        assert draft_region_text.encode("utf-8") == prompt_file.read_bytes()

        appendix_text = _extract_region_body(stub_raw, "appendix_research_prompt")
        assert _HAND_AUTHORED_PROMPT in appendix_text

        with get_engine().connect() as conn:
            row = (
                conn.execute(
                    sa_text(
                        "SELECT prompt_text, doc_path, status FROM research_prompts "
                        "WHERE registry_id = :rid"
                    ),
                    {"rid": "aido-R-901"},
                )
                .mappings()
                .first()
            )

        assert row is not None
        assert row["prompt_text"] is not None
        assert row["prompt_text"].encode("utf-8") == prompt_file.read_bytes()
        assert row["doc_path"] == str(stub_out)
    finally:
        reset_engine()


def test_draft_research_prompt_file_missing_and_empty_fail_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path))

    monkeypatch.setattr(
        sys,
        "argv",
        ["aido", "draft", "research", "--prompt-file", str(tmp_path / "nope.md")],
    )
    with pytest.raises(SystemExit) as exc_missing:
        cli_main()
    assert exc_missing.value.code != 0

    empty_file = tmp_path / "empty.md"
    empty_file.write_text("   \n\t\n", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["aido", "draft", "research", "--prompt-file", str(empty_file)],
    )
    with pytest.raises(SystemExit) as exc_empty:
        cli_main()
    assert exc_empty.value.code != 0
