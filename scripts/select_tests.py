#!/usr/bin/env python3
"""Run only the pytest files a change selects; never the full suite.

Usage::

    python scripts/select_tests.py [BASE] [-- PYTEST-ARGS ...]

The change is every file that differs between the merge-base of ``BASE``
(default ``origin/main``) and ``HEAD``. A test file is selected when it changed,
when it imports a changed module, when it is named for a changed file
(``test_mod.py`` for ``mod.py``), when its text names a changed file's
repository path, or when it builds the end of that path from string parts
(``Path(__file__).parent / "scripts" / "mod.py"`` or ``Path("scripts", "mod.py")``). A file is every dotted suffix of two or more parts of its path, so
``src/pkg/mod.py`` is ``pkg.mod`` and ``backend/app/mod.py`` is ``app.mod``; a
package's ``__init__.py`` is also its bare name. When nothing is selected, the script
prints ``left to CI and the scheduled full run`` and exits 0. It never widens a
selection to the full suite; the full suite runs on a schedule against main. A test
marked ``full_suite`` runs the whole suite inside itself, so a selected one is always
deselected here, combined with any ``-m`` expression passed after ``--``; when that
leaves nothing to run, the script prints the same line and exits 0. Selected tests
are grouped by the nearest directory holding a pytest config, and each group runs in
its own pytest call from that directory, so a nested project's config applies to its
own tests.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

LEFT = "left to CI and the scheduled full run"
FULL_SUITE_MARKER = "full_suite"
NO_TESTS_RAN = 5
CONFIG_SECTIONS = {
    "pytest.ini": "",
    "pyproject.toml": "[tool.pytest",
    "tox.ini": "[pytest]",
    "setup.cfg": "[tool:pytest]",
}


def git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def is_test_file(path: str) -> bool:
    name = Path(path).name
    test_name = name.startswith("test_") or name.endswith("_test.py")
    return path.endswith(".py") and test_name


def module_names(path: str) -> set[str]:
    if not path.endswith(".py"):
        return set()
    parts = Path(path).with_suffix("").parts
    package = parts[-1] == "__init__"
    if package:
        parts = parts[:-1]
    shortest = 1 if package or len(parts) == 1 else 2
    return {".".join(parts[start:]) for start in range(len(parts) - shortest + 1)}


def imported(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def imports(names: set[str], module: str) -> bool:
    return any(name == module or name.startswith(f"{module}.") for name in names)


PATH_CALLS = {"Path", "PurePath", "PosixPath", "WindowsPath", "joinpath", "join"}


def trailing_strings(nodes: list[ast.expr]) -> list[str]:
    parts: list[str] = []
    for node in reversed(nodes):
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            break
        parts.insert(0, node.value)
    return parts


def divided(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return divided(node.left) + divided(node.right)
    return [node]


def call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def joined_paths(tree: ast.Module) -> set[str]:
    joined: set[str] = set()
    for node in ast.walk(tree):
        parts: list[str] = []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            parts = trailing_strings(divided(node))
        elif isinstance(node, ast.Call) and call_name(node) in PATH_CALLS:
            parts = trailing_strings(list(node.args))
        if len(parts) > 1:
            joined.add("/".join(part.strip("/") for part in parts))
    return joined


def builds(joined: set[str], ref: str) -> bool:
    return any(ref == path or ref.endswith(f"/{path}") for path in joined)


def references(path: str) -> set[str]:
    names = {path}
    if path.startswith("template/"):
        names.add(path.removeprefix("template/"))
    names.update({name.removesuffix(".jinja") for name in names})
    return {name for name in names if "/" in name}


def say(line: str) -> None:
    sys.stdout.write(f"{line}\n")
    sys.stdout.flush()


def select(root: Path, changed: list[str]) -> list[str]:
    tracked = git(root, "ls-files").stdout.splitlines()
    tests = [path for path in tracked if is_test_file(path)]
    sources = [path for path in changed if not is_test_file(path)]
    modules = set().union(*map(module_names, sources))
    refs = set().union(*map(references, sources))
    stems = {Path(path).stem for path in sources if path.endswith(".py")}
    chosen = [path for path in changed if is_test_file(path) and path in tests]
    for path in tests:
        if path in chosen or not (root / path).is_file():
            continue
        text = (root / path).read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            tree = ast.Module(body=[], type_ignores=[])
        names = imported(tree)
        joined = joined_paths(tree)
        hit_module = any(imports(names, module) for module in modules)
        stem = Path(path).stem.removeprefix("test_").removesuffix("_test")
        named = any(ref in text or builds(joined, ref) for ref in refs)
        if hit_module or stem in stems or named:
            chosen.append(path)
    return chosen


def holds_config(directory: Path) -> bool:
    for name, section in CONFIG_SECTIONS.items():
        config = directory / name
        if config.is_file():
            text = config.read_text(encoding="utf-8", errors="replace")
            if section in text:
                return True
    return False


def by_config_root(root: Path, chosen: list[str]) -> dict[Path, list[str]]:
    groups: dict[Path, list[str]] = {}
    for path in chosen:
        directory = (root / path).parent
        while directory != root and not holds_config(directory):
            directory = directory.parent
        groups.setdefault(directory, []).append(path)
    return groups


def without_full_suite(extra: list[str]) -> list[str]:
    exclude = f"not {FULL_SUITE_MARKER}"
    args: list[str] = []
    expression = ""
    index = 0
    while index < len(extra):
        arg = extra[index]
        if arg == "-m" and index + 1 < len(extra):
            expression = extra[index + 1]
            index += 2
            continue
        if arg.startswith("-m") and len(arg) > 2 and not arg.startswith("--"):
            expression = arg[2:]
        else:
            args.append(arg)
        index += 1
    marker = f"({expression}) and {exclude}" if expression else exclude
    return [*args, "-m", marker]


def main(argv: list[str]) -> int:
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    base = argv[0] if argv else "origin/main"
    top = git(Path.cwd(), "rev-parse", "--show-toplevel").stdout.strip()
    root = Path(top or ".")
    merge_base = git(root, "merge-base", base, "HEAD")
    if merge_base.returncode != 0:
        say(f"select_tests: no merge-base with {base}: {merge_base.stderr.strip()}")
        say(LEFT)
        return 0
    start = merge_base.stdout.strip()
    diff = git(root, "diff", "--name-only", "--no-renames", start, "HEAD")
    changed = [path for path in diff.stdout.splitlines() if (root / path).is_file()]
    chosen = select(root, changed)
    if not chosen:
        say(LEFT)
        return 0
    say(f"select_tests: {len(chosen)} test file(s) selected")
    for path in chosen:
        say(f"  {path}")
    codes: list[int] = []
    for directory, paths in by_config_root(root, chosen).items():
        local = [Path(path).relative_to(directory.relative_to(root)) for path in paths]
        command = [sys.executable, "-m", "pytest", *without_full_suite(extra)]
        command += [str(path) for path in local]
        codes.append(subprocess.run(command, cwd=directory, check=False).returncode)
    if all(code == NO_TESTS_RAN for code in codes):
        say(LEFT)
        return 0
    return next((code for code in codes if code not in (0, NO_TESTS_RAN)), 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
