"""Regression tests for TASK-0: rules-family mirror check must fail closed."""

from __future__ import annotations

from pathlib import Path

from aido.cli_doc_contract import check_ac_rules_sync


def test_given_retired_aido_ac_rules_mirror_markers_when_checked_then_error_is_returned(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(
        "<!-- doc:ac-rules:canonical:begin -->\n- Rule one.\n<!-- doc:ac-rules:canonical:end -->\n",
        encoding="utf-8",
    )
    doc = tmp_path / "plan.md"
    legacy_open = "<!-- " + "aido:ac-rules:mirror:begin -->"
    legacy_close = "<!-- /" + "aido:ac-rules:mirror:end -->"
    raw = f"# Plan\n\n{legacy_open}\n- Divergent rule.\n{legacy_close}\n"

    findings = check_ac_rules_sync(doc, raw, canonical_source=canonical)

    assert any(f.severity == "ERROR" for f in findings), findings
    assert any("retired" in f.message.lower() or "malformed" in f.message.lower() for f in findings)


def test_given_unclosed_doc_ac_rules_mirror_marker_when_checked_then_error_is_returned(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(
        "<!-- doc:ac-rules:canonical:begin -->\n- Rule one.\n<!-- doc:ac-rules:canonical:end -->\n",
        encoding="utf-8",
    )
    doc = tmp_path / "plan.md"
    raw = "# Plan\n\n<!-- doc:ac-rules:mirror:begin -->\n- Divergent rule.\n"

    findings = check_ac_rules_sync(doc, raw, canonical_source=canonical)

    assert any(f.severity == "ERROR" for f in findings), findings


def test_given_plain_doc_with_no_mirror_markers_when_checked_then_no_findings(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(
        "<!-- doc:ac-rules:canonical:begin -->\n- Rule one.\n<!-- doc:ac-rules:canonical:end -->\n",
        encoding="utf-8",
    )
    doc = tmp_path / "notes.md"
    raw = "# Plain Notes\n\nNo mirror block here.\n"

    assert check_ac_rules_sync(doc, raw, canonical_source=canonical) == []


def test_given_fenced_example_of_retired_marker_when_checked_then_no_findings(
    tmp_path: Path,
) -> None:
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(
        "<!-- doc:ac-rules:canonical:begin -->\n- Rule one.\n<!-- doc:ac-rules:canonical:end -->\n",
        encoding="utf-8",
    )
    doc = tmp_path / "docs.md"
    legacy_open = "<!-- " + "aido:ac-rules:mirror:begin -->"
    raw = f"# Docs\n\n```markdown\n{legacy_open}\n```\n"

    assert check_ac_rules_sync(doc, raw, canonical_source=canonical) == []
