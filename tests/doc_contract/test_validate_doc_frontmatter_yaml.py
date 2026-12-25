"""TASK-0: aido validate-doc must reject invalid YAML frontmatter."""

from __future__ import annotations

import argparse
from pathlib import Path

from aido.cli_doc_contract import _validate_one, cmd_validate_doc
from aido.doc_contract.region_writer import extract_frontmatter

_VALID_BODY = (
    '<!-- doc:region name="overview" kind="replaceable" -->\n'
    "# Overview\n"
    '<!-- /doc:region name="overview" -->\n'
)


def _args(path: Path) -> argparse.Namespace:
    return argparse.Namespace(path=str(path), strict=False)


def test_given_unquoted_colon_in_title_when_validate_doc_runs_then_it_reports_invalid_yaml(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "nova-mvp-poc.md"
    doc.write_text(
        "---\n"
        "title: Nova MVP/PoC: VC-incubator idea-generation platform\n"
        "category: design\n"
        'template_version: "design-1.0.0"\n'
        "---\n" + _VALID_BODY,
        encoding="utf-8",
    )

    findings = _validate_one(doc, prior_content=None)
    errors = [f for f in findings if f.severity == "ERROR"]

    assert any("InvalidYAMLFrontmatter" in f.message for f in errors), findings
    assert cmd_validate_doc(_args(doc)) == 1
    assert extract_frontmatter(doc.read_text(encoding="utf-8")) is not None


def test_given_invalid_yaml_in_auxiliary_doc_when_validate_doc_runs_then_it_reports_invalid_yaml(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "notes.md"
    doc.write_text(
        "---\ntitle: Something: Broken\ncategory: notes\n---\n# Body\n",
        encoding="utf-8",
    )

    findings = _validate_one(doc, prior_content=None)
    errors = [f for f in findings if f.severity == "ERROR"]

    assert any("InvalidYAMLFrontmatter" in f.message for f in errors), findings
    assert cmd_validate_doc(_args(doc)) == 1


def test_given_invalid_block_sequence_under_empty_list_when_validate_doc_runs_then_it_reports_invalid_yaml(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "bad-list.md"
    doc.write_text(
        "---\n"
        'title: "Valid Title"\n'
        "category: design\n"
        'template_version: "design-1.0.0"\n'
        "related_docs: []\n"
        "  - docs/other.md\n"
        "---\n" + _VALID_BODY,
        encoding="utf-8",
    )

    findings = _validate_one(doc, prior_content=None)
    errors = [f for f in findings if f.severity == "ERROR"]

    assert any("InvalidYAMLFrontmatter" in f.message for f in errors), findings


def test_given_quoted_colon_in_title_when_validate_doc_runs_then_it_passes(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "valid.md"
    doc.write_text(
        "---\n"
        'title: "Nova MVP/PoC: VC-incubator idea-generation platform"\n'
        "category: design\n"
        'template_version: "design-1.0.0"\n'
        "---\n" + _VALID_BODY,
        encoding="utf-8",
    )

    findings = _validate_one(doc, prior_content=None)
    errors = [f for f in findings if f.severity == "ERROR"]

    assert errors == []
    assert cmd_validate_doc(_args(doc)) == 0


def test_given_doc_without_frontmatter_when_validate_doc_runs_then_it_passes(
    tmp_path: Path,
) -> None:
    doc = tmp_path / "plain.md"
    doc.write_text("# Plain markdown\n\nNo frontmatter here.\n", encoding="utf-8")

    assert _validate_one(doc, prior_content=None) == []
    assert cmd_validate_doc(_args(doc)) == 0
