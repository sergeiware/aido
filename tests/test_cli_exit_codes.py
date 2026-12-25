"""Regression: the CLI must propagate a command handler's int return code as the exit code.

`cmd_validate_doc` / `cmd_validate_docs` return 1 on validation errors, but `main()`
discarded the return value — so `aido validate-doc` always exited 0 and the pre-commit
doc-validation hook (`if ! aido validate-doc "$doc"`) silently passed malformed docs.
"""

from __future__ import annotations

import pytest

from aido import cli


def test_validate_doc_missing_file_exits_nonzero(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_NO_DEP_CHECK", "1")
    monkeypatch.setattr("sys.argv", ["aido", "validate-doc", str(tmp_path / "nope.md")])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_validate_doc_malformed_exits_nonzero(monkeypatch, tmp_path):
    bad = tmp_path / "bad.md"
    # category=design → a contract-governed doc; an unclosed region marker is a
    # structural ERROR (MissingClosingMarker).
    bad.write_text(
        '---\ntitle: x\ncategory: design\ntemplate_version: "design-1.0.0"\n---\n'
        '# Bad\n<!-- doc:region name="overview" kind="replaceable" -->\nno close\n'
    )
    monkeypatch.setenv("AIDO_NO_DEP_CHECK", "1")
    monkeypatch.setattr("sys.argv", ["aido", "validate-doc", str(bad)])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


@pytest.mark.parametrize("version", ["1.0.0", "2.0.0"])
def test_validate_doc_valid_exits_zero(monkeypatch, tmp_path, version):
    # A well-formed spec doc (minimal) must exit 0 (SystemExit(0) or clean return).
    good = tmp_path / "good.md"
    good.write_text(
        '---\ntitle: x\ncategory: spec\ntags: [x]\nstatus: draft\nsource: "t"\n'
        f'template_version: "spec-{version}"\n---\n'
        "# X\n"
        '<!-- doc:region name="overview" kind="replaceable" -->\nhi\n'
        '<!-- /doc:region name="overview" -->\n'
        '<!-- doc:region name="spec" kind="replaceable" -->\nbody\n'
        '<!-- /doc:region name="spec" -->\n'
        '<!-- doc:region name="approval_log" kind="append_only" -->\n\n'
        '<!-- /doc:region name="approval_log" -->\n'
    )
    monkeypatch.setenv("AIDO_NO_DEP_CHECK", "1")
    monkeypatch.setattr("sys.argv", ["aido", "validate-doc", str(good)])
    # Either a clean return (None → no SystemExit) or SystemExit(0)/(None).
    try:
        cli.main()
    except SystemExit as exc:
        assert exc.code in (0, None)
