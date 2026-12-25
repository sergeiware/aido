from pathlib import Path

import pytest

from aido.doc_contract.migrations.rename_markers import MigrationError, migrate_paths, migrate_text


def test_migrate_text_rewrites_both_marker_families_and_preserves_content() -> None:
    raw = (
        'before\n<!-- aido:region name="overview" kind="replaceable" -->\n'
        'body\n<!-- /aido:region name="overview" -->\n'
        "<!-- aido:ac-rules:mirror:begin -->\nrules\n"
        "<!-- aido:ac-rules:mirror:end -->\n"
        "<!-- aido:bugfix-rules:canonical:begin -->\nchecks\n"
        "<!-- aido:bugfix-rules:canonical:end -->\nafter\n"
    )

    result = migrate_text(raw)

    assert result.replacements == 6
    assert result.unknown_markers == ()
    assert result.text == raw.replace("aido:", "doc:")


def test_migrate_text_is_idempotent() -> None:
    migrated = '<!-- doc:region name="overview" kind="replaceable" -->\n'

    result = migrate_text(migrated)

    assert result.text == migrated
    assert result.replacements == 0


def test_migrate_text_reports_unknown_marker_without_changing_it() -> None:
    raw = "<!-- aido:unknown:begin -->\n"

    result = migrate_text(raw)

    assert result.text == raw
    assert result.unknown_markers == ("<!-- aido:unknown:begin -->",)


@pytest.mark.parametrize(
    "raw",
    [
        '<!-- aido:region name="overview" kind="replaceable" -->\n',
        '<!-- /aido:region name="overview" -->\n',
        '<!-- aido:region name="overview" kind="replaceable" -->\n<!-- /aido:region name="other" -->\n',
    ],
)
def test_migrate_text_fails_on_unclosed_or_mismatched_regions(raw: str) -> None:
    with pytest.raises(MigrationError):
        migrate_text(raw)


def test_migrate_paths_is_idempotent_after_apply(tmp_path: Path) -> None:
    document = tmp_path / "doc.md"
    document.write_text(
        '<!-- aido:region name="overview" kind="replaceable" -->\n'
        '<!-- /aido:region name="overview" -->\n',
        encoding="utf-8",
    )

    replacements, diagnostics = migrate_paths([tmp_path], apply=True)
    again, second_diagnostics = migrate_paths([tmp_path], apply=True)

    assert replacements == 2
    assert any(line.startswith("MIGRATED") for line in diagnostics)
    assert again == 0
    assert second_diagnostics == []
