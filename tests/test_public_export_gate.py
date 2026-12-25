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


def _unguarded_missing_aido_imports(src_root: Path) -> list[tuple[str, int, str]]:
    import ast

    mods: set[str] = set()
    for py_file in src_root.rglob("*.py"):
        rel = py_file.relative_to(src_root).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts.pop()
        mods.add(".".join(parts))

    def _catches_import_error(try_node: ast.Try) -> bool:
        for handler in try_node.handlers:
            if handler.type is None:
                return True
            types_to_check = (
                handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
            )
            for item in types_to_check:
                if isinstance(item, ast.Name) and item.id in {
                    "ImportError",
                    "ModuleNotFoundError",
                    "Exception",
                }:
                    return True
        return False

    unguarded: list[tuple[str, int, str]] = []

    def _visit(
        node: ast.AST,
        in_import_guard: bool,
        rel_str: str,
        pkg_parts: list[str],
    ) -> None:
        if isinstance(node, ast.Try):
            guarded = in_import_guard or _catches_import_error(node)
            for child in node.body:
                _visit(child, guarded, rel_str, pkg_parts)
            for handler in node.handlers:
                for child in handler.body:
                    _visit(child, in_import_guard, rel_str, pkg_parts)
            for child in node.orelse:
                _visit(child, in_import_guard, rel_str, pkg_parts)
            for child in node.finalbody:
                _visit(child, in_import_guard, rel_str, pkg_parts)
            return
        if not in_import_guard:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("aido.") and alias.name not in mods:
                        unguarded.append((rel_str, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom):
                base_parts = (
                    pkg_parts[: len(pkg_parts) - node.level + 1] if node.level else []
                ) + ([node.module] if node.module else [])
                base = ".".join(base_parts)
                if base.startswith("aido") and base not in mods:
                    unguarded.append((rel_str, node.lineno, base))
                elif base == "aido":
                    for alias in node.names:
                        target = f"aido.{alias.name}"
                        if target not in mods:
                            unguarded.append((rel_str, node.lineno, target))
        for child in ast.iter_child_nodes(node):
            _visit(child, in_import_guard, rel_str, pkg_parts)

    for py_file in sorted(src_root.rglob("*.py")):
        rel_str = py_file.relative_to(src_root.parent).as_posix()
        pkg_parts = list(py_file.relative_to(src_root).with_suffix("").parts[:-1])
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        _visit(tree, False, rel_str, pkg_parts)
    return unguarded


def test_shipped_src_tree_has_no_unguarded_imports_of_missing_aido_modules() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert _unguarded_missing_aido_imports(repo_root / "src") == []


def test_unguarded_import_scanner_detects_missing_module(tmp_path: Path) -> None:
    src = tmp_path / "src"
    pkg = src / "aido"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "bad.py").write_text("from aido.missing_mod import thing\n", encoding="utf-8")
    (pkg / "good.py").write_text(
        "try:\n    from aido.missing_mod import thing\nexcept ImportError:\n    thing = None\n",
        encoding="utf-8",
    )
    assert _unguarded_missing_aido_imports(src) == [("src/aido/bad.py", 1, "aido.missing_mod")]
