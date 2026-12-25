"""Repo context generator — AST-level skeleton for LLM prompts.

Generates function signatures, struct/trait definitions, and module structure
WITHOUT method bodies. Provides architectural context at 10-100x compression
vs full file contents.

Starts with grep-based extraction (no dependencies). Can upgrade to tree-sitter later.
"""

from __future__ import annotations

import os
import re
import subprocess


def generate_repo_skeleton(
    files: list[str],
    max_tokens: int = 4000,
    project_root: str = "",
) -> str:
    """Generate AST-level skeleton for given files.

    Extracts: fn signatures, struct/trait/enum/impl definitions, pub mod declarations.
    Strips: method bodies, comments, blank lines.

    Args:
        files: List of file paths (absolute or relative to project_root).
        max_tokens: Approximate token budget (1 token ≈ 4 chars).
        project_root: Base path for resolving relative file paths.

    Returns:
        Formatted skeleton string, one section per file.
    """
    if not files:
        return "(no files specified)"

    max_chars = max_tokens * 4
    sections: list[str] = []
    total_chars = 0

    for file_path in files:
        full_path = os.path.join(project_root, file_path) if project_root else file_path
        if not os.path.exists(full_path):
            continue

        ext = os.path.splitext(file_path)[1]
        if ext == ".rs":
            skeleton = _extract_rust_skeleton(full_path)
        elif ext == ".py":
            skeleton = _extract_python_skeleton(full_path)
        elif ext in (".ts", ".tsx", ".js", ".jsx"):
            skeleton = _extract_typescript_skeleton(full_path)
        else:
            continue

        if not skeleton.strip():
            continue

        # Relative path for display
        display_path = file_path
        if project_root and file_path.startswith(project_root):
            display_path = file_path[len(project_root) :].lstrip("/")

        section = f"### {display_path}\n```\n{skeleton}\n```\n"
        if total_chars + len(section) > max_chars:
            sections.append(f"### ... ({len(files) - len(sections)} more files truncated)")
            break
        sections.append(section)
        total_chars += len(section)

    return "\n".join(sections) if sections else "(no extractable content)"


def _extract_rust_skeleton(path: str) -> str:
    """Extract Rust skeleton — signatures without bodies."""
    lines: list[str] = []
    try:
        with open(path) as f:
            content = f.read()
    except OSError:
        return ""

    # Match: pub/fn/struct/trait/enum/impl/mod/use/type declarations
    # These match against stripped (no leading whitespace) lines
    patterns = [
        r"^(pub(\(.+?\))?\s+)?(unsafe\s+)?(fn\s+\w+.*?)(\{|;)",  # function signatures
        r"^(pub(\(.+?\))?\s+)?(struct\s+\w+.*?)(\{|;)",  # struct declarations
        r"^(pub(\(.+?\))?\s+)?(trait\s+\w+.*?)\{",  # trait declarations
        r"^(pub(\(.+?\))?\s+)?(enum\s+\w+.*?)\{",  # enum declarations
        r"^impl\b.*\{",  # impl blocks (never pub)
        r"^(pub(\(.+?\))?\s+)?(mod\s+\w+)",  # module declarations
        r"^(pub(\(.+?\))?\s+)?(type\s+\w+\s*=.*?);",  # type aliases
        r"^(pub(\(.+?\))?\s+)?(use\s+.*?);",  # use statements
    ]

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "/*")):
            continue
        for pattern in patterns:
            if re.match(pattern, stripped):
                # Clean up: remove body, keep just signature
                clean = re.sub(r"\{.*", "{ ... }", stripped)
                lines.append(clean)
                break

    return "\n".join(lines)


def _extract_python_skeleton(path: str) -> str:
    """Extract Python skeleton — class/function signatures with docstrings."""
    lines: list[str] = []
    try:
        with open(path) as f:
            content = f.readlines()
    except OSError:
        return ""

    for i, line in enumerate(content):
        stripped = line.strip()
        if stripped.startswith(("class ", "def ")):
            lines.append(stripped)
            # Include docstring if present
            if i + 1 < len(content):
                next_line = content[i + 1].strip()
                if next_line.startswith(('"""', "'''")):
                    lines.append(f"    {next_line}")
        elif stripped.startswith(("from ", "import ")):
            lines.append(stripped)

    return "\n".join(lines)


def _extract_typescript_skeleton(path: str) -> str:
    """Extract TypeScript skeleton — exports, interfaces, function signatures."""
    lines: list[str] = []
    try:
        with open(path) as f:
            content = f.read()
    except OSError:
        return ""

    patterns = [
        r"^export\s+(interface|type|class|function|const|enum)\s+",
        r"^(interface|type|class|function|const|enum)\s+",
        r"^import\s+",
    ]

    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "/*")):
            continue
        for pattern in patterns:
            if re.match(pattern, stripped):
                clean = re.sub(r"\{.*", "{ ... }", stripped)
                lines.append(clean)
                break

    return "\n".join(lines)


def get_changed_files(base_branch: str = "main") -> list[str]:
    """Get list of files changed relative to a base branch."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", f"{base_branch}...HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if result.returncode == 0:
            return [f for f in result.stdout.strip().splitlines() if f]
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return []
