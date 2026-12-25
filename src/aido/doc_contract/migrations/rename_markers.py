"""Rename legacy ``aido:`` doc-contract markers to the ``doc:`` grammar.

Run with ``python -m aido.doc_contract.migrations.rename_markers --apply PATH ...``.
The migration is deliberately separate from the runtime parser: after the fleet
flip, the parser accepts only the new grammar while this one-shot tool retains
the knowledge required to transform old documents.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

_MARKER_RE = re.compile(r"<!--\s*/?aido:[^>]*-->")
_REGION_OPEN_RE = re.compile(
    r'^<!-- aido:region name="(?P<name>[^"]+)" kind="[^"]+"(?: [a-z_][a-z0-9_]*="[^"]*")* -->$'
)
_REGION_CLOSE_RE = re.compile(r'^<!-- /aido:region name="(?P<name>[^"]+)"(?: kind="[^"]+")? -->$')
_AC_RULES_RE = re.compile(r"^<!-- aido:ac-rules:(?:mirror|canonical):(?:begin|end) -->$")
_BUGFIX_RULES_RE = re.compile(r"^<!-- aido:bugfix-rules:(?:mirror|canonical):(?:begin|end) -->$")
_MARKDOWN_SUFFIXES = {".md", ".jinja"}


class MigrationError(ValueError):
    """The input cannot be safely rewritten."""


@dataclass(frozen=True)
class MigrationResult:
    text: str
    replacements: int
    unknown_markers: tuple[str, ...]


def _validate_legacy_regions(text: str) -> None:
    """Reject malformed, nested, or mismatched legacy regions before rewriting."""
    open_name: str | None = None
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.rstrip()
        if "aido:region" not in stripped:
            continue
        opening = _REGION_OPEN_RE.match(stripped)
        closing = _REGION_CLOSE_RE.match(stripped)
        if opening:
            if open_name is not None:
                raise MigrationError(
                    f"line {line_no}: region '{opening.group('name')}' opens before "
                    f"'{open_name}' closes"
                )
            open_name = opening.group("name")
            continue
        if closing:
            if open_name is None:
                raise MigrationError(
                    f"line {line_no}: closing region '{closing.group('name')}' has no opening marker"
                )
            if closing.group("name") != open_name:
                raise MigrationError(
                    f"line {line_no}: closing region '{closing.group('name')}' does not match "
                    f"'{open_name}'"
                )
            open_name = None
            continue
        if stripped.lstrip().startswith("<!--"):
            raise MigrationError(f"line {line_no}: malformed legacy region marker")
    if open_name is not None:
        raise MigrationError(f"region '{open_name}' has no closing marker")


def migrate_text(text: str) -> MigrationResult:
    """Return a safe, idempotent old-to-new marker rewrite for one document."""
    _validate_legacy_regions(text)
    unknown: list[str] = []

    def replace(match: re.Match[str]) -> str:
        marker = match.group(0)
        if not (
            _REGION_OPEN_RE.match(marker)
            or _REGION_CLOSE_RE.match(marker)
            or _AC_RULES_RE.match(marker)
            or _BUGFIX_RULES_RE.match(marker)
        ):
            unknown.append(marker)
            return marker
        return marker.replace("aido:", "doc:", 1)

    rewritten = _MARKER_RE.sub(replace, text)
    return MigrationResult(
        text=rewritten,
        replacements=text.count("aido:") - rewritten.count("aido:"),
        unknown_markers=tuple(unknown),
    )


def _iter_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            files.extend(
                candidate
                for candidate in path.rglob("*")
                if candidate.is_file()
                and candidate.suffix in _MARKDOWN_SUFFIXES
                and ".git" not in candidate.parts
                and not ("docs" in candidate.parts and "roadmap" in candidate.parts)
            )
        else:
            raise MigrationError(f"{path} does not exist")
    return sorted(set(files))


def migrate_paths(paths: list[Path], *, apply: bool = False) -> tuple[int, list[str]]:
    """Migrate eligible files, returning replacement count and diagnostics."""
    replacements = 0
    diagnostics: list[str] = []
    for path in _iter_files(paths):
        text = path.read_text(encoding="utf-8")
        try:
            result = migrate_text(text)
        except MigrationError as exc:
            diagnostics.append(f"ERROR {path}: {exc}")
            continue
        if result.unknown_markers:
            diagnostics.extend(f"UNKNOWN {path}: {marker}" for marker in result.unknown_markers)
        if result.text != text:
            replacements += result.replacements
            if apply:
                path.write_text(result.text, encoding="utf-8")
            diagnostics.append(f"MIGRATED {path}: {result.replacements} marker(s)")
    return replacements, diagnostics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="write changes (default: dry run)")
    parser.add_argument("paths", nargs="+", type=Path, help="files or directories to migrate")
    args = parser.parse_args(argv)
    try:
        replacements, diagnostics = migrate_paths(args.paths, apply=args.apply)
    except MigrationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)  # noqa: T201 -- CLI diagnostic output
        return 1
    print("\n".join(diagnostics))  # noqa: T201 -- CLI diagnostic output
    print(f"{replacements} marker(s) {'rewritten' if args.apply else 'would be rewritten'}")  # noqa: T201 -- CLI diagnostic output
    return 1 if any(line.startswith(("ERROR", "UNKNOWN")) for line in diagnostics) else 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
