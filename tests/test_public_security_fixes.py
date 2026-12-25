"""Regression tests for security and data-loss findings fixed before public aido release."""

from __future__ import annotations

from pathlib import Path

from aido.doc_contract.region_writer import update_frontmatter_field
from aido.nodes.citation_format import normalize_source_entry, renumber_footnotes
from scripts import audit_deps, check_public_export, check_workflow_runner_safety


def test_normalize_source_entry_preserves_lead_text():
    out = normalize_source_entry("1", "[^1]: Smith, J. (2024). [Title](https://example.com). note")
    assert "Smith, J. (2024)." in out
    assert "[Title](https://example.com)." in out
    assert "note" in out


def test_renumber_footnotes_keeps_definitions_at_original_position():
    doc = (
        "<!-- aido:region name=body -->\n"
        "Claim[^b] and[^a].\n\n"
        "[^a]: Second\n"
        "[^b]: First\n\n"
        "<!-- /aido:region -->\n"
    )
    out = renumber_footnotes(doc)
    assert out.index("[^1]: First") < out.index("<!-- /aido:region -->")
    assert out.index("[^2]: Second") < out.index("<!-- /aido:region -->")


def test_update_frontmatter_field_never_mutates_body(tmp_path: Path):
    doc = tmp_path / "doc.md"
    doc.write_text("---\ntitle: demo\n---\n\nstatus: body-value\n", encoding="utf-8")
    update_frontmatter_field(doc, "status", "active")
    text = doc.read_text(encoding="utf-8")
    assert "status: body-value" in text
    head, _, body = text.partition("\n---\n")
    assert "status: active" in head
    assert "status: body-value" in body


def test_audit_deps_fails_closed_when_detail_fetch_missing():
    exit_code, _ = audit_deps.decide(
        [
            {
                "package": "pkg",
                "version": "1.0",
                "id": "GHSA-1",
                "severity": "UNKNOWN",
                "detail_missing": True,
            }
        ],
        allowlist=set(),
        fail_on="HIGH",
    )
    assert exit_code == 1


def test_check_public_export_manifest_mode_fails_when_denylist_missing(tmp_path: Path):
    manifest = tmp_path / check_public_export.MANIFEST_PATH
    manifest.parent.mkdir(parents=True)
    manifest.write_text('include = ["README.md"]\nexclude = []\n', encoding="utf-8")
    rc = check_public_export.check_manifest_mode(tmp_path, denylist_path=tmp_path / "missing.toml")
    assert rc == 1


def test_workflow_runner_safety_checks_reusable_workflow_call(tmp_path: Path):
    wf = tmp_path / "reusable.yml"
    wf.write_text(
        "on:\n  workflow_call:\njobs:\n  build:\n    runs-on: self-hosted\n",
        encoding="utf-8",
    )
    errors = check_workflow_runner_safety.check_workflow(wf)
    assert errors


def test_write_dsn_to_bashrc_shell_quotes_special_characters(tmp_path: Path, monkeypatch):
    from aido import db_setup

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    dsn = "postgresql+psycopg://u:p$HOME`id`@localhost:5432/aido"
    db_setup._write_dsn_to_bashrc(dsn)
    line = (tmp_path / ".bashrc").read_text(encoding="utf-8").strip()
    assert line == f"export AIDO_DB_DSN='{dsn}'"
