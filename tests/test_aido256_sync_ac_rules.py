"""TASK-0: bulk sync only the doc:ac-rules mirror block."""

from __future__ import annotations

import argparse
from pathlib import Path

from aido.cli_doc_contract import (
    _extract_marked_block,
    _sync_ac_rules_file,
    cmd_sync_ac_rules,
)

_CANONICAL_RULES = (
    "- Each acceptance criterion is independently testable.\n- Each criterion is falsifiable.\n"
)
_STALE_RULES = "- Old wording.\n"


def _canonical_doc() -> str:
    return (
        "# Task authoring standards\n\n"
        "<!-- doc:ac-rules:canonical:begin -->\n"
        f"{_CANONICAL_RULES}"
        "<!-- doc:ac-rules:canonical:end -->\n"
    )


def _mirroring_doc(rules: str) -> str:
    return (
        '---\ncategory: plan\ntemplate_version: "plan-1.0.0"\n---\n\n'
        '<!-- doc:region name="overview" kind="replaceable" -->\n'
        "## Overview\n\nA plan.\n"
        '<!-- /doc:region name="overview" -->\n\n'
        "<!-- doc:ac-rules:mirror:begin -->\n"
        f"{rules}"
        "<!-- doc:ac-rules:mirror:end -->\n"
    )


def _run(tmp_path: Path, *, apply: bool) -> tuple[Path, Path, int]:
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(_canonical_doc(), encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "aido.yaml").write_text("", encoding="utf-8")
    doc = project / "doc.md"
    doc.write_text(_mirroring_doc(_STALE_RULES), encoding="utf-8")
    rc = cmd_sync_ac_rules(
        argparse.Namespace(
            apply=apply,
            dry_run=not apply,
            canonical_source=str(canonical),
            base_dir=str(tmp_path),
        )
    )
    return canonical, doc, rc


def test_sync_replaces_drift_with_byte_identical_canonical_content(tmp_path):
    canonical, doc, rc = _run(tmp_path, apply=True)

    assert rc == 0
    assert _extract_marked_block(
        doc.read_text(encoding="utf-8"), "mirror"
    ) == _extract_marked_block(canonical.read_text(encoding="utf-8"), "canonical")


def test_dry_run_reports_drift_without_writing(tmp_path):
    _, doc, rc = _run(tmp_path, apply=False)

    assert rc == 0
    # _extract_marked_block captures the raw text between markers verbatim,
    # including the newline right after `begin -->` that _mirroring_doc emits.
    assert _extract_marked_block(doc.read_text(encoding="utf-8"), "mirror") == "\n" + _STALE_RULES


def test_already_synced_file_is_left_untouched(tmp_path):
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(_canonical_doc(), encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "aido.yaml").write_text("", encoding="utf-8")
    doc = project / "doc.md"
    original = _mirroring_doc(_CANONICAL_RULES)
    doc.write_text(original, encoding="utf-8")

    rc = cmd_sync_ac_rules(
        argparse.Namespace(
            apply=True,
            dry_run=False,
            canonical_source=str(canonical),
            base_dir=str(tmp_path),
        )
    )

    assert rc == 0
    assert doc.read_text(encoding="utf-8") == original


def test_failed_validation_restores_the_original_document(tmp_path):
    canonical = tmp_path / "task-authoring-standards.md"
    canonical.write_text(_canonical_doc(), encoding="utf-8")
    doc = tmp_path / "invalid.md"
    original = (
        "---\ncategory: plan\n---\n"
        "<!-- doc:ac-rules:mirror:begin -->\n- old\n"
        "<!-- doc:ac-rules:mirror:end -->\n"
    )
    doc.write_text(original, encoding="utf-8")

    status, _ = _sync_ac_rules_file(
        doc,
        canonical_source=canonical,
        canonical=_extract_marked_block(_canonical_doc(), "canonical") or "",
        apply=True,
    )

    assert status == "error"
    assert doc.read_text(encoding="utf-8") == original
