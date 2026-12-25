"""Tests for the fail-closed public export and doc-visibility gate."""

from pathlib import Path

from scripts.check_public_export import check_public_paths, check_public_tree_mode, load_denylist


def _write_sample_denylist(tmp_path: Path) -> Path:
    cfg = tmp_path / "denylist.toml"
    cfg.write_text(
        """[[rules]]
name = "example-client"
pattern = '(?i)\\bsynthetic\\s+client\\s+alpha\\b'

[[rules]]
name = "example-host"
pattern = '(?i)\\bsynthetic-host-99\\b'
""",
        encoding="utf-8",
    )
    return cfg


def test_missing_visibility_tag_on_doc_is_refused(tmp_path: Path):
    doc = tmp_path / "docs" / "guide" / "untagged.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("# Untagged Guide\n\nNo frontmatter here.\n", encoding="utf-8")

    violations = check_public_paths(tmp_path, ["docs/guide/untagged.md"], ())
    assert any("missing-public-doc-tag" in v for v in violations)


def test_private_visibility_tag_on_doc_is_refused(tmp_path: Path):
    doc = tmp_path / "docs" / "guide" / "internal.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("---\ntitle: Internal\nvisibility: private\n---\n\nPrivate.\n", encoding="utf-8")

    violations = check_public_paths(tmp_path, ["docs/guide/internal.md"], ())
    assert any("missing-public-doc-tag" in v for v in violations)


def test_forbidden_working_doc_and_build_dirs_are_refused(tmp_path: Path):
    doc = tmp_path / "docs" / "research" / "note.md"
    doc.parent.mkdir(parents=True)
    doc.write_text("---\ntitle: Note\nvisibility: public\n---\n\nWorking note.\n", encoding="utf-8")
    artifact = tmp_path / "build" / "lib" / "mod.py"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("X = 1\n", encoding="utf-8")

    violations = check_public_paths(tmp_path, ["docs/research/note.md", "build/lib/mod.py"], ())
    assert "forbidden-path: docs/research/note.md" in violations
    assert "forbidden-path: build/lib/mod.py" in violations


def test_denylist_catches_planted_synthetic_terms(tmp_path: Path):
    denylist = load_denylist(_write_sample_denylist(tmp_path))
    sample_doc = tmp_path / "docs" / "guide" / "bad.md"
    sample_doc.parent.mkdir(parents=True)
    sample_doc.write_text(
        "---\ntitle: Bad\nvisibility: public\n---\n\nReference to Synthetic Client Alpha.\n",
        encoding="utf-8",
    )
    sample_code = tmp_path / "src" / "example.py"
    sample_code.parent.mkdir(parents=True)
    sample_code.write_text('HOST = "synthetic-host-99"\n', encoding="utf-8")

    violations = check_public_paths(tmp_path, ["docs/guide/bad.md", "src/example.py"], denylist)
    assert any("forbidden-content(example-client): docs/guide/bad.md" in v for v in violations)
    assert any("forbidden-content(example-host): src/example.py" in v for v in violations)


def test_valid_public_tree_passes_cleanly(tmp_path: Path):
    denylist_path = _write_sample_denylist(tmp_path)
    tree = tmp_path / "public-tree"
    doc = tree / "docs" / "guide" / "ok.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(
        "---\ntitle: OK\nvisibility: public\n---\n\nClean public guide.\n", encoding="utf-8"
    )
    code = tree / "src" / "ok.py"
    code.parent.mkdir(parents=True)
    code.write_text('VALUE = "ok"\n', encoding="utf-8")

    assert check_public_tree_mode(tree, denylist_path=denylist_path) == 0
