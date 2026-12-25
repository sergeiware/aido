"""Fail-closed public export, public-tree, and archive visibility/denylist gate."""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
import tomllib
import zipfile
from collections import Counter
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from subprocess import CalledProcessError
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = Path("config/public-export.toml")
PRIVATE_DENYLIST_PATH = Path("config/private-export-denylist.toml")
PUBLIC_DENYLIST_PATH = Path("config/public-denylist.toml")
Disposition = Literal["include", "exclude", "unlisted"]

FORBIDDEN_PUBLIC_PREFIXES: tuple[str, ...] = (
    "docs/research/",
    "docs/audits/",
    "docs/held/",
    "docs/conversations/",
    "docs/analysis/",
    "docs/archive/",
    "docs/bugs/",
    "docs/handoffs/",
    "docs/plans/",
    "docs/procedures/",
    "docs/roadmap/",
    "docs/docket/",
    "data/",
    "runs/",
    "build/",
    "dist/",
    ".beads/",
    ".claude/",
    ".gemini/",
    ".githooks/",
    "src/aido/_bundled_docs/",
)

TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".md",
        ".toml",
        ".yaml",
        ".yml",
        ".json",
        ".txt",
        ".sh",
        ".jinja",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".css",
        ".html",
        ".ini",
        ".cfg",
        ".example",
        ".mako",
        ".sql",
    }
)


@dataclass(frozen=True)
class ExportManifest:
    include: frozenset[str]
    exclude: tuple[str, ...]
    identity_scrub: dict[str, str]

    def excludes(self, path: str) -> bool:
        """Match literal directory prefixes and case-sensitive file patterns."""
        return any(
            path == rule[:-1] or path.startswith(rule)
            if rule.endswith("/")
            else fnmatchcase(path, rule)
            for rule in self.exclude
        )

    def disposition(self, path: str) -> Disposition:
        if self.excludes(path):
            return "exclude"
        return "include" if path in self.include else "unlisted"


def load_manifest(path: Path) -> ExportManifest:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    include, exclude, scrub = (data[key] for key in ("include", "exclude", "identity_scrub"))
    if not all(
        isinstance(rules, list) and all(isinstance(rule, str) and rule for rule in rules)
        for rules in (include, exclude)
    ):
        msg = "Path rules must be arrays of nonempty strings"
        raise ValueError(msg)
    if not isinstance(scrub, dict) or not all(
        isinstance(reason, str) and reason.strip() for reason in scrub.values()
    ):
        msg = "Identity review entries must give a reason for each path"
        raise ValueError(msg)
    return ExportManifest(frozenset(include), tuple(exclude), scrub)


def load_denylist(path: Path) -> tuple[tuple[str, re.Pattern[str]], ...]:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    rules = data.get("rules", [])
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for entry in rules:
        name = entry["name"]
        pattern = entry["pattern"]
        compiled.append((name, re.compile(pattern)))
    return tuple(compiled)


def parse_frontmatter(text: str) -> dict[str, str]:
    """Parse simple top-level YAML frontmatter key/value pairs."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return meta
        key, sep, value = line.partition(":")
        if sep and key.strip():
            meta[key.strip()] = value.strip().strip("\"'")
    return {}


def is_forbidden_public_path(rel: str, *, allow_sdist_egg_info: bool = False) -> bool:
    if any(rel == pref[:-1] or rel.startswith(pref) for pref in FORBIDDEN_PUBLIC_PREFIXES):
        return True
    parts = rel.split("/")
    suffixes = (".pyc",) if allow_sdist_egg_info else (".egg-info", ".pyc")
    return any(part == "__pycache__" or part.endswith(suffixes) for part in parts)


def _is_text_name(rel: str) -> bool:
    p = Path(rel)
    return p.suffix.lower() in TEXT_SUFFIXES or p.name in {
        "Makefile",
        "LICENSE",
        "NOTICE",
        ".env.example",
        ".gitignore",
        ".editorconfig",
    }


def check_public_paths(
    root: Path,
    public_paths: list[str],
    denylist: tuple[tuple[str, re.Pattern[str]], ...],
) -> list[str]:
    """Validate forbidden prefixes, mandatory doc visibility tags, and content denylist."""
    violations: list[str] = []
    for rel in sorted(public_paths):
        if is_forbidden_public_path(rel):
            violations.append(f"forbidden-path: {rel}")
            continue
        file_path = root / rel
        if not file_path.is_file():
            violations.append(f"missing-file: {rel}")
            continue
        if rel.startswith("docs/") and rel.endswith(".md"):
            try:
                text = file_path.read_text(encoding="utf-8")
            except OSError as exc:
                violations.append(f"unreadable-doc: {rel}: {exc}")
                continue
            meta = parse_frontmatter(text)
            vis = meta.get("visibility", "").lower()
            if vis != "public":
                violations.append(
                    f"missing-public-doc-tag: {rel} (expected frontmatter visibility: public, got {vis!r})"
                )
        if not _is_text_name(rel):
            continue
        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError as exc:
            violations.append(f"unreadable-file: {rel}: {exc}")
            continue
        for rule_name, pattern in denylist:
            if pattern.search(content):
                violations.append(f"forbidden-content({rule_name}): {rel}")
    return violations


def check_archive(
    archive_path: Path, denylist: tuple[tuple[str, re.Pattern[str]], ...]
) -> list[str]:
    """Scan every entry in a wheel (.whl) or sdist (.tar.gz) archive."""
    violations: list[str] = []
    if archive_path.suffix in {".whl", ".zip"}:
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename
                if is_forbidden_public_path(name) or "_bundled_docs" in name:
                    violations.append(f"forbidden-archive-path: {archive_path.name}:{name}")
                    continue
                if _is_text_name(name):
                    content = zf.read(info).decode("utf-8", errors="ignore")
                    for rule_name, pattern in denylist:
                        if pattern.search(content):
                            violations.append(
                                f"forbidden-archive-content({rule_name}): {archive_path.name}:{name}"
                            )
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                rel = "/".join(parts[1:]) if len(parts) > 1 else member.name
                if (
                    is_forbidden_public_path(rel, allow_sdist_egg_info=True)
                    or "_bundled_docs" in rel
                ):
                    violations.append(f"forbidden-archive-path: {archive_path.name}:{rel}")
                    continue
                if _is_text_name(rel):
                    stream = tf.extractfile(member)
                    if stream is not None:
                        content = stream.read().decode("utf-8", errors="ignore")
                        for rule_name, pattern in denylist:
                            if pattern.search(content):
                                violations.append(
                                    f"forbidden-archive-content({rule_name}): {archive_path.name}:{rel}"
                                )
    return violations


def check_manifest_mode(root: Path, denylist_path: Path | None = None) -> int:
    from scripts.comment_ratchet import tracked_files

    try:
        manifest = load_manifest(root / MANIFEST_PATH)
        paths = sorted(set(tracked_files(root)))
        effective_denylist = denylist_path or (root / PUBLIC_DENYLIST_PATH)
        if not effective_denylist.is_file():
            print(f"Public export denylist not found: {effective_denylist}", file=sys.stderr)
            return 1
        denylist = load_denylist(effective_denylist)
    except (OSError, CalledProcessError, ValueError, KeyError) as exc:
        print(f"Could not read the manifest or tracked paths: {exc}", file=sys.stderr)
        return 1

    counts: Counter[Disposition] = Counter()
    included_paths: list[str] = []
    for position, path in enumerate(paths, start=1):
        disposition = manifest.disposition(path)
        counts[disposition] += 1
        if disposition == "include":
            included_paths.append(path)
        elif disposition == "unlisted":
            print(f"Unlisted tracked path at position {position}: {path}", file=sys.stderr)

    overlaps = [p for p in sorted(manifest.include) if manifest.excludes(p)]
    for path in overlaps:
        print(f"Include rule matches an exclusion: {path}", file=sys.stderr)

    violations = check_public_paths(root, included_paths, denylist)
    for violation in violations:
        print(f"EXPORT GATE VIOLATION: {violation}", file=sys.stderr)

    print(
        f"include: {counts['include']}, exclude: {counts['exclude']}, "
        f"unlisted: {counts['unlisted']}, violations: {len(violations)}"
    )
    return int(bool(overlaps or counts["unlisted"] or violations))


def check_public_tree_mode(
    root: Path,
    denylist_path: Path | None = None,
    archives: list[Path] | None = None,
) -> int:
    effective_denylist = denylist_path or (root / PUBLIC_DENYLIST_PATH)
    if not effective_denylist.is_file():
        print(f"Denylist config not found: {effective_denylist}", file=sys.stderr)
        return 1
    denylist = load_denylist(effective_denylist)
    all_files = sorted(
        str(p.relative_to(root)).replace("\\", "/")
        for p in root.rglob("*")
        if p.is_file() and ".git" not in p.parts
    )
    violations = check_public_paths(root, all_files, denylist)
    for archive in archives or []:
        violations.extend(check_archive(archive.resolve(), denylist))
    for violation in violations:
        print(f"PUBLIC TREE GATE VIOLATION: {violation}", file=sys.stderr)
    print(
        f"scanned_files: {len(all_files)}, archives: {len(archives or [])}, violations: {len(violations)}"
    )
    return int(bool(violations))


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(
        description="Validate public export manifest, tree, and archives."
    )
    parser.add_argument(
        "--public-tree",
        type=Path,
        default=None,
        help="Validate an exported or standalone public tree directly.",
    )
    parser.add_argument(
        "--denylist",
        type=Path,
        default=None,
        help="TOML denylist file with [[rules]] name/pattern entries.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        action="append",
        default=[],
        help="Wheel (.whl) or sdist (.tar.gz) archive to scan with the same denylist.",
    )
    args = parser.parse_args(argv)
    if args.public_tree is not None:
        return check_public_tree_mode(args.public_tree.resolve(), args.denylist, args.archive)
    return check_manifest_mode(root, args.denylist)


if __name__ == "__main__":
    sys.exit(main())
