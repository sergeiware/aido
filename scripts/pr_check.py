import argparse
import ast
import os
import sys
from pathlib import Path
from subprocess import run

SHARED_CONFIG = {
    ".python-version",
    "pyproject.toml",
    "pytest.ini",
    "pytest_memory_guard.py",
    "setup.cfg",
    "uv.lock",
}
FAST_MARKERS = "not (integration or live_mcp_search or live_claude_cli)"


def source_module(path: Path) -> str:
    parts = path.with_suffix("").parts
    parts = parts[1:] if parts[0] == "src" else parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imported_modules(test: Path) -> set[str]:
    tree = ast.parse(test.read_bytes(), filename=str(test))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = test.parts[: -node.level] if node.level else ()
            module = ".".join((*parent, node.module or "")).strip(".")
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def associated_test(test: Path, sources: list[Path]) -> bool:
    imports = imported_modules(test)
    for path in sources:
        package = path.stem == "__init__"
        stem = path.parent.name if package else path.stem
        prefix = f"test_{stem}"
        module = source_module(path)
        if (
            test.stem == prefix
            or test.stem.startswith(f"{prefix}_")
            or test.stem == f"{stem}_test"
            or module in imports
            or (package and any(name.startswith(f"{module}.") for name in imports))
        ):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check paths from a NUL-delimited Git diff on stdin."
    )
    parser.add_argument("--ruff-config")
    args = parser.parse_args()
    changed = {Path(os.fsdecode(path)) for path in sys.stdin.buffer.read().split(b"\0") if path}
    python_paths = sorted(path for path in changed if path.suffix == ".py")
    existing = [str(path) for path in python_paths if path.is_file()]
    if existing:
        config = ["--config", args.ruff_config] if args.ruff_config else []
        for command in (["check"], ["format", "--check"]):
            rc = run(
                [sys.executable, "-m", "ruff", *command, *config, "--", *existing], check=False
            ).returncode
            if rc:
                return rc

    shared = any(path.as_posix() in SHARED_CONFIG or path.name == "conftest.py" for path in changed)
    if shared:
        print("Selected tests: fast set (excluding integration and live tests)", flush=True)
        pytest_args = ["-m", FAST_MARKERS, "tests"]
    else:
        sources = [path for path in python_paths if path.parts[0] in {"src", "scripts"}]
        tests = sorted(
            test.as_posix()
            for test in Path("tests").rglob("*.py")
            if (test.name.startswith("test_") or test.name.endswith("_test.py"))
            and (test in changed or (sources and associated_test(test, sources)))
        )
        print("Selected tests:", " ".join(tests) if tests else "none", flush=True)
        if not tests:
            return 0
        pytest_args = tests
    return run(
        [sys.executable, "-m", "pytest", "-q", "--tb=native", *pytest_args], check=False
    ).returncode


if __name__ == "__main__":
    sys.exit(main())
