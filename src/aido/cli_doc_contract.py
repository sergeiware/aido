"""TASK-0 Phase 2 CLI commands.

Three command surfaces:
  - `aido stub create --kind <kind> --title "<title>" <path>`     (T-2.1)
  - `aido migrate-doc / migrate-docs / migrate-all-projects`      (T-2.2)
  - `aido validate-doc / validate-docs`                           (T-2.3)

All commands return exit codes per the design § Migration + Validation CLI Spec:
  0 = success / clean
  1 = any ERROR (per-file or per-doc)

The migration commands default to `--dry-run` so they never write without
explicit confirmation.
"""
# ruff: noqa: T201  # CLI module — print() is the intended output channel

from __future__ import annotations

import argparse
import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import structlog
import yaml

from aido.aido_config import projects_root
from aido.canonical_resources import (
    CanonicalResourceError,
    default_package_fallback,
    resolve_canonical,
)
from aido.doc_contract import (
    CURRENT_VERSION,
    DocContractError,
    DocKindUnknown,
    FileExists,
    MalformedMarker,
    MismatchedRegionName,
    MissingClosingMarker,
    NestedRegionError,
    RegionKind,
    StubTemplateNotFound,
    UnknownDocKind,
    UnknownTemplateVersion,
    create_stub,
    extract_frontmatter,
    get_registry_for_doc,
    has_markers,
    has_retired_markers,
    known_kinds,
    load_registry,
    parse_regions,
    rename_retired_markers,
    resolve_kind,
    valid_kinds,
)
from aido.doc_contract.region_registry import current_version

log = structlog.get_logger("aido.cli_doc_contract")


# ---------------------------------------------------------------------------
# `aido stub create`
# ---------------------------------------------------------------------------


def cmd_stub_create(args: argparse.Namespace) -> int:
    """`aido stub create --kind <kind> --title "<title>" [--task X] [--jira Y] [--force] <path>`."""
    try:
        out = create_stub(
            Path(args.path),
            kind=args.kind,
            title=args.title,
            task=args.task,
            jira=args.jira,
            force=args.force,
            repo_root=Path.cwd(),
        )
    except UnknownDocKind as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except FileExists as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except StubTemplateNotFound as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    except DocContractError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    from aido.doc_contract.region_registry import current_version

    print(
        f"Created stub: {out} (kind={args.kind}, "
        f"template_version={args.kind}-{current_version(args.kind)})"
    )
    return 0


# ---------------------------------------------------------------------------
# `aido validate-doc` / `aido validate-docs`
# ---------------------------------------------------------------------------


@dataclass
class ValidationFinding:
    severity: str  # "ERROR" or "WARNING"
    message: str


def check_ambiguous_items_preservation(
    prior_content: str, current_content: str, path: Path
) -> list[ValidationFinding]:
    """AD-5 (b): pure function — detect silent drops from the ambiguous_items region.

    Compares the prior committed version of the ambiguous_items region content
    against the current content. If prior had unresolved items (non-placeholder,
    non-empty lines) that are now absent and no `[RESOLVED]` marker covers them,
    surface a WARNING.

    This function is intentionally pure (no I/O, no git) so it can be unit-tested
    with two strings. `_validate_one` wires in the prior_content from git.

    Args:
        prior_content:  Text of the prior ambiguous_items region (from git HEAD).
        current_content: Text of the current ambiguous_items region (from disk).
        path:           Doc path, used only for the warning message.

    Returns:
        Zero or one WARNING findings.
    """
    _PLACEHOLDER_TOKENS = ("(none yet", "(none —", "(empty")

    def _is_substantive(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        return any(
            not any(ln.lower().startswith(tok) for tok in _PLACEHOLDER_TOKENS)
            for ln in lines
            if not ln.startswith("#")  # ignore section headings
        )

    if not _is_substantive(prior_content):
        return []  # nothing to preserve — prior was empty/placeholder

    if _is_substantive(current_content):
        return []  # current still has content — no silent drop detected

    # Prior had items; current is empty/placeholder — possible silent drop.
    return [
        ValidationFinding(
            "WARNING",
            f"{path}: ambiguous_items region shrank since last commit — "
            "verify no unresolved items were silently dropped. "
            "Run `git diff HEAD -- {path}` to inspect.",
        )
    ]


def _read_prior_region_content(path: Path, region_name: str) -> str | None:
    """Read the content of a named region from the last git-committed version of path.

    Returns None (silently) if git is unavailable, the file is new (not in HEAD),
    or any other error occurs. Callers treat None as "skip the check."
    """
    import subprocess

    try:
        # Resolve the path relative to the git root (required by `git show HEAD:<relpath>`).
        root_result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if root_result.returncode != 0:
            return None
        git_root = Path(root_result.stdout.strip())
        try:
            rel = path.resolve().relative_to(git_root)
        except ValueError:
            return None  # path outside the git repo

        result = subprocess.run(
            ["git", "show", f"HEAD:{rel}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode != 0:
            return None
        prior_raw = result.stdout
    except Exception:  # noqa: BLE001
        return None

    try:
        from aido.doc_contract import parse_regions

        regions = parse_regions(prior_raw)
        target = next((r for r in regions if r.name == region_name), None)
        if target is None:
            return None
        lines = prior_raw.splitlines(keepends=True)
        return "".join(lines[target.content_start_line - 1 : target.close_line - 1])
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# TASK-0 T-06: AC-rules inline-reminder ⇄ canonical sync check
# ---------------------------------------------------------------------------
#
# Documents that carry a short inline AC-rules reminder mark it between
# `doc:ac-rules:mirror:{begin,end}` markers. The single source of truth is the
# block between equivalent `canonical` markers in the resolver-selected
# `procedures/task-authoring-standards.md`. This deterministic check fails when a
# reminder diverges, so it can never silently drift (the real enforcement layer
# behind the advisory HTML sync-comment + session-config rule).


def _extract_marked_block(text: str, name: str, family: str = "ac-rules") -> str | None:
    """Return text between a matching pair of strict ``doc:`` family markers."""
    pattern = re.compile(
        rf"<!--\s*doc:{re.escape(family)}:{re.escape(name)}:begin\s*-->(.*?)"
        rf"<!--\s*doc:{re.escape(family)}:{re.escape(name)}:end\s*-->",
        re.DOTALL,
    )
    match = pattern.search(text)
    return match.group(1) if match else None


def _replace_marked_block(
    text: str, name: str, content: str, family: str = "ac-rules"
) -> str | None:
    """Replace one strict ``doc:`` family marker block, preserving its markers.

    Returns ``None`` when the requested block is absent.  The content is copied
    verbatim so a mirror can be made byte-identical to its canonical source.
    """
    pattern = re.compile(
        rf"(<!--\s*doc:{re.escape(family)}:{re.escape(name)}:begin\s*-->)(.*?)"
        rf"(<!--\s*doc:{re.escape(family)}:{re.escape(name)}:end\s*-->)",
        re.DOTALL,
    )
    updated, count = pattern.subn(
        lambda match: match.group(1) + content + match.group(3), text, count=1
    )
    return updated if count else None


def _normalize_rules(block: str) -> list[str]:
    """Normalize a rules block to a list of stripped, non-empty lines for comparison."""
    return [ln.strip() for ln in block.splitlines() if ln.strip()]


def _canonical_resolution_start(path: Path) -> Path:
    """Resolve isolated docs from the CLI's working context, like stub creation does."""
    return path.parent if _detect_repo_root(path.parent) is not None else Path.cwd()


def _check_rules_family_sync(
    path: Path,
    raw: str,
    *,
    family: str,
    label: str,
    canonical_relpath: str,
    canonical_source: Path | None = None,
) -> list[ValidationFinding]:
    """Check one rules-family mirror block against its canonical resource."""
    mirror = _extract_marked_block(raw, "mirror", family)
    if mirror is None:
        from aido.nodes.citation_enforcement import (
            strip_fenced_code_blocks,
            strip_inline_code_spans,
        )

        scan = strip_inline_code_spans(strip_fenced_code_blocks(raw))
        retired_re = re.compile(rf"<!--\s*/?aido:{re.escape(family)}:mirror:(?:begin|end)\s*-->")
        if retired_re.search(scan):
            return [
                ValidationFinding(
                    "ERROR",
                    f"{family}: retired 'aido:{family}:mirror' marker found; rename to "
                    f"'doc:{family}:mirror' so {label} sync validation cannot be bypassed.",
                )
            ]
        unpaired_re = re.compile(rf"<!--\s*/?doc:{re.escape(family)}:mirror:(?:begin|end)\s*-->")
        if unpaired_re.search(scan):
            return [
                ValidationFinding(
                    "ERROR",
                    f"{family}: malformed or unclosed 'doc:{family}:mirror' marker block.",
                )
            ]
        return []  # not a mirroring doc — nothing to check
    try:
        if canonical_source is None:
            practices = resolve_canonical(
                canonical_relpath,
                start=_canonical_resolution_start(path),
                mode="working-tree",
                allow_package_fallback=default_package_fallback(path),
            )
            canonical_text = practices.read_text(encoding="utf-8")
            practices_name = practices.name
        else:
            canonical_text = canonical_source.read_text(encoding="utf-8")
            practices_name = str(canonical_source)
    except (CanonicalResourceError, OSError, UnicodeError):
        severity = "ERROR" if _detect_repo_root(path.parent) is not None else "WARNING"
        return [
            ValidationFinding(
                severity,
                f"{family}: doc has an inline {label} reminder but no "
                f"{canonical_relpath} was found to validate it against.",
            )
        ]
    try:
        canonical = _extract_marked_block(canonical_text, "canonical", family)
    except UnicodeError:
        canonical = None
    if canonical is None:
        return [
            ValidationFinding(
                "ERROR",
                f"{family}: {practices_name} has no doc:{family}:canonical block to mirror.",
            )
        ]
    normalized_mirror = _normalize_rules(mirror)
    normalized_canonical = _normalize_rules(canonical)
    if normalized_mirror == normalized_canonical:
        return []
    return [
        ValidationFinding(
            "ERROR",
            f"{family}: inline {label} reminder diverges from the canonical block in "
            f"{practices_name}. Re-sync the template's doc:{family}:mirror block.",
        )
    ]


def check_ac_rules_sync(
    path: Path, raw: str, *, canonical_source: Path | None = None
) -> list[ValidationFinding]:
    """T-06: a doc's inline AC-rules reminder must match the canonical snippet.

    No-op for docs without an `ac-rules:mirror` block. Any divergence from the
    live canonical block returns an ERROR. An isolated document without
    repository context gets a WARNING because there is no canonical source to
    resolve yet.
    """
    return _check_rules_family_sync(
        path,
        raw,
        family="ac-rules",
        label="AC-rules",
        canonical_relpath="procedures/task-authoring-standards.md",
        canonical_source=canonical_source,
    )


def check_ac_rigor_sync(
    path: Path, raw: str, *, canonical_source: Path | None = None
) -> list[ValidationFinding]:
    """TASK-0 D-6: a doc's Spec-Rigor reminder must match the canonical snippet.

    No-op for docs without an `ac-rigor:mirror` block; the same canonical procedure
    as the AC rules, scoped to its own marker pair.
    """
    return _check_rules_family_sync(
        path,
        raw,
        family="ac-rigor",
        label="Spec-Rigor",
        canonical_relpath="procedures/task-authoring-standards.md",
        canonical_source=canonical_source,
    )


def check_bugfix_rules_sync(path: Path, raw: str) -> list[ValidationFinding]:
    """Sync-check a bugfix-rules mirror block against its canonical procedure."""
    return _check_rules_family_sync(
        path,
        raw,
        family="bugfix-rules",
        label="bug-fix rules",
        canonical_relpath="procedures/root-cause-and-fix.md",
    )


# ---------------------------------------------------------------------------
# TASK-0 Phase 1B Step 3: marked acceptance-criteria schemas
# ---------------------------------------------------------------------------

_AC_FORMATS = frozenset(
    {"ears", "decision-table", "state-machine", "formula", "gherkin", "property", "contract"}
)
_AC_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_FENCED_CODE_OPEN_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,}).*$")
_FENCED_CODE_CLOSE_RE = re.compile(r"^[ \t]{0,3}(?P<fence>`{3,}|~{3,})[ \t]*$")


def _is_escaped(text: str, index: int) -> bool:
    """Whether the character at *index* is preceded by an odd backslash run."""
    backslashes = 0
    index -= 1
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _mask_markdown_code(text: str) -> str:
    """Mask fenced blocks and matched backtick code spans without changing offsets.

    Unlike ``strip_fenced_code_blocks``, this preserves every character position so a
    marker match in the masked copy can still slice its AC scope from the real ``raw``.
    Backtick delimiter runs follow Markdown's matching-run rule, which covers multiple
    spans per line and code containing single backticks; escaped or unclosed delimiters
    remain ordinary text.

    Without this, ``check_ac_format_schemas`` mistakes a documentation *example* of the
    marker syntax for a real one. The doc:ac-rules:mirror block embedded in every AC
    section (task-authoring-standards.md, mirrored into every doc STUB) illustrates the
    syntax inline: `` `<!-- ac-format: <value> ... --> ... <!-- /ac-format -->` ``. That
    literal text starts with ``ac-format:`` but ``<value>`` is not a valid format name,
    so the unmasked scanner reports it as a "malformed ac-format marker" in *every* doc
    that includes the standard AC-rules block — not a narrow edge case.
    """
    masked = list(text)

    # Fenced blocks must be masked before inline spans.  The line-oriented scan keeps
    # every newline and character offset intact, unlike the citation checker helper.
    fence_char: str | None = None
    fence_length = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        if fence_char is None:
            opening = _FENCED_CODE_OPEN_RE.match(content)
            if opening is not None:
                fence = opening.group("fence")
                fence_char = fence[0]
                fence_length = len(fence)
                masked[offset : offset + len(content)] = " " * len(content)
        else:
            masked[offset : offset + len(content)] = " " * len(content)
            closing = _FENCED_CODE_CLOSE_RE.match(content)
            if (
                closing is not None
                and closing.group("fence")[0] == fence_char
                and len(closing.group("fence")) >= fence_length
            ):
                fence_char = None
                fence_length = 0
        offset += len(line)

    index = 0
    while index < len(text):
        if masked[index] != "`" or _is_escaped(text, index):
            index += 1
            continue
        delimiter_end = index + 1
        while delimiter_end < len(text) and text[delimiter_end] == "`":
            delimiter_end += 1
        delimiter_length = delimiter_end - index
        closing_start = delimiter_end
        while closing_start < len(text):
            if text[closing_start] != "`":
                closing_start += 1
                continue
            closing_end = closing_start + 1
            while closing_end < len(text) and text[closing_end] == "`":
                closing_end += 1
            if (
                not _is_escaped(text, closing_start)
                and closing_end - closing_start == delimiter_length
            ):
                masked[delimiter_end:closing_start] = " " * (closing_start - delimiter_end)
                index = closing_end
                break
            closing_start = closing_end
        else:
            index = delimiter_end
    return "".join(masked)


_AC_OPEN_RE = re.compile(
    r"^\s*ac-format:[ \t]+(?P<value>[A-Za-z][A-Za-z0-9-]*)"
    r'(?P<attrs>(?:[ \t]+[A-Za-z][A-Za-z0-9_-]*="(?:[^"\\]|\\["\\])*")*)[ \t]*$'
)
_AC_ATTR_RE = re.compile(r'([A-Za-z][A-Za-z0-9_-]*)="((?:[^"\\]|\\["\\])*)"')


def _ac_finding(path: Path, message: str, severity: str = "ERROR") -> ValidationFinding:
    return ValidationFinding(severity, f"{path}: {message}")


def _markdown_tables(scope: str) -> list[tuple[list[str], list[list[str]]]]:
    """Return pipe-table headers and rows from a scope (a small structural parser)."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    lines = scope.splitlines()
    index = 0
    while index + 1 < len(lines):
        if not (
            lines[index].lstrip().startswith("|") and lines[index + 1].lstrip().startswith("|")
        ):
            index += 1
            continue
        header = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        separator = [cell.strip() for cell in lines[index + 1].strip().strip("|").split("|")]
        if not header or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separator):
            index += 1
            continue
        index += 2
        rows: list[list[str]] = []
        while index < len(lines) and lines[index].lstrip().startswith("|"):
            rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
            index += 1
        tables.append((header, rows))
    return tables


def _require_attrs(
    path: Path, value: str, attrs: dict[str, str], required: tuple[str, ...]
) -> list[ValidationFinding]:
    findings: list[ValidationFinding] = []
    for key in required:
        if not attrs.get(key, "").strip():
            findings.append(
                _ac_finding(path, f"ac-format '{value}' missing required attribute '{key}'")
            )
    return findings


def _validate_ac_scope(
    path: Path, value: str, attrs: dict[str, str], scope: str
) -> list[ValidationFinding]:
    """Validate the cheap, deterministic structural portion of one marked AC."""
    findings = _require_attrs(path, value, attrs, ("id",))
    if attrs.get("id", "").strip() and not re.fullmatch(r"AC-.+", attrs["id"].strip()):
        findings.append(_ac_finding(path, f"ac-format '{value}' has invalid id '{attrs['id']}'"))

    human_review = attrs.get("verification") == "human-review"
    if human_review:
        findings.extend(_require_attrs(path, value, attrs, ("rationale",)))
        if value not in {"ears", "decision-table", "state-machine", "formula"}:
            findings.append(
                _ac_finding(path, f"human-review is not permitted for ac-format '{value}'")
            )
        else:
            findings.append(
                _ac_finding(path, f"ac-format '{value}' uses verification=human-review", "WARNING")
            )
    else:
        findings.extend(_require_attrs(path, value, attrs, ("verifier",)))

    required = {
        "decision-table": ("coverage",),
        "state-machine": ("initial", "coverage"),
    }.get(value, ())
    findings.extend(_require_attrs(path, value, attrs, required))
    if value == "state-machine" and attrs.get("coverage") not in {
        "all-transitions",
        "all-states",
        "all-transitions-plus-invalid",
    }:
        findings.append(
            _ac_finding(path, "state-machine coverage must be a supported vocabulary value")
        )

    tables = _markdown_tables(scope)
    if value == "decision-table":
        if len(tables) != 1:
            findings.append(_ac_finding(path, "decision-table requires exactly one Markdown table"))
        else:
            header, rows = tables[0]
            rule_index = header.index("Rule") if "Rule" in header else -1
            if rule_index < 0:
                findings.append(_ac_finding(path, "decision-table table missing 'Rule' column"))
            elif not rows or any(len(row) <= rule_index or not row[rule_index] for row in rows):
                findings.append(_ac_finding(path, "decision-table requires non-empty rule IDs"))
            elif len({row[rule_index] for row in rows}) != len(rows):
                findings.append(_ac_finding(path, "decision-table has duplicate rule ID"))
            if not any(column.startswith("IF ") for column in header):
                findings.append(_ac_finding(path, "decision-table requires an 'IF' column"))
            outcomes = [i for i, column in enumerate(header) if column.startswith("THEN ")]
            if not outcomes:
                findings.append(_ac_finding(path, "decision-table requires a 'THEN' column"))
            elif any(len(row) <= i or not row[i] for row in rows for i in outcomes):
                findings.append(_ac_finding(path, "decision-table has a blank result cell"))
    elif value == "state-machine":
        if (
            not re.search(r"(?im)^States:\s*.+", scope)
            or not (
                re.search(r"(?im)^Initial state:\s*.+", scope)
                or re.search(r"(?im)^States:.*\binitial\b", scope)
            )
            or not re.search(r"(?im)^Event alphabet:\s*.+", scope)
            or not re.search(r"(?im)^Terminal states:\s*.+", scope)
        ):
            findings.append(
                _ac_finding(path, "state-machine is missing state, event, or terminal declaration")
            )
        wanted = {"Transition", "Source", "Event", "Guard", "Target", "Observable outcome"}
        table = next((table for table in tables if wanted.issubset(table[0])), None)
        if table is None:
            findings.append(
                _ac_finding(path, "state-machine requires its transition table columns")
            )
        else:
            header, rows = table
            indexes = [header.index(key) for key in wanted]
            transition_index = header.index("Transition")
            if any(len(row) <= index or not row[index] for row in rows for index in indexes):
                findings.append(
                    _ac_finding(path, "state-machine transition table has an empty required cell")
                )
            elif len({row[transition_index] for row in rows}) != len(rows):
                findings.append(_ac_finding(path, "state-machine has duplicate transition ID"))
        if not re.search(r"invalid.transition|out-of-scope", scope, re.IGNORECASE):
            findings.append(_ac_finding(path, "state-machine lacks invalid-transition behavior"))
    elif value == "formula":
        symbol_table = next(
            (
                table
                for table in tables
                if {"Symbol", "Meaning", "Type and domain", "Unit/source"}.issubset(table[0])
            ),
            None,
        )
        vector_table = next((table for table in tables if "Expected" in table[0]), None)
        equations = [line for line in scope.splitlines() if "=" in line and "|" not in line]
        if not equations:
            findings.append(_ac_finding(path, "formula requires a displayed equation"))
        if symbol_table is None:
            findings.append(_ac_finding(path, "formula requires its symbol table"))
        elif equations:
            symbol_index = symbol_table[0].index("Symbol")
            declared = {
                row[symbol_index]
                for row in symbol_table[1]
                if len(row) > symbol_index and row[symbol_index]
            }
            equation_symbols = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", " ".join(equations)))
            if equation_symbols - declared:
                findings.append(_ac_finding(path, "formula symbol table omits an equation symbol"))
        if (
            vector_table is None
            or not vector_table[1]
            or not re.search(
                r"invalid|validation error|out-of-domain|missing", scope, re.IGNORECASE
            )
        ):
            findings.append(_ac_finding(path, "formula requires an invalid-input test vector"))
        if (
            equations
            and ("/" in "\n".join(equations) or "." in "\n".join(equations))
            and not re.search(r"rounding|tolerance", scope, re.IGNORECASE)
        ):
            findings.append(_ac_finding(path, "formula requires a rounding/tolerance statement"))
        if not re.search(r"empirical status", scope, re.IGNORECASE):
            findings.append(_ac_finding(path, "formula requires an empirical-status statement"))
    elif value == "gherkin":
        blocks = re.findall(r"(?ms)^```gherkin[ \t]*\n(.*?)^```[ \t]*$", scope)
        if len(blocks) != 1:
            findings.append(_ac_finding(path, "gherkin requires exactly one fenced gherkin block"))
        else:
            block = blocks[0]
            scenarios = re.findall(r"(?m)^\s*Scenario(?: Outline)?:\s*\S.+$", block)
            if len(scenarios) != 1:
                findings.append(
                    _ac_finding(path, "gherkin requires exactly one non-empty Scenario")
                )
            for keyword in ("Given", "When", "Then"):
                if not re.search(rf"(?m)^\s*{keyword}\s+\S", block):
                    findings.append(
                        _ac_finding(path, f"gherkin requires a non-empty {keyword} step")
                    )
            if "Scenario Outline:" in block:
                match = re.search(r"(?ms)^\s*Examples:\s*\n\s*\|([^\n]+)\|\s*\n\s*\|", block)
                if match is None:
                    findings.append(
                        _ac_finding(path, "gherkin Scenario Outline requires Examples rows")
                    )
                else:
                    columns = {cell.strip() for cell in match.group(1).split("|")}
                    missing = set(re.findall(r"<([^>]+)>", block)) - columns
                    if missing:
                        findings.append(
                            _ac_finding(path, "gherkin Examples missing placeholder column")
                        )
    elif value == "property":
        labels = ("Property", "Domain", "Edge case", "Counterexample handling")
        for label in labels:
            matches = re.findall(rf"(?m)^\*\*{re.escape(label)}:\*\*[ \t]*(\S.*)$", scope)
            if len(matches) != 1:
                findings.append(
                    _ac_finding(path, f"property requires one non-empty '**{label}:**' field")
                )
    elif value == "contract":
        labels = ("Preconditions", "Postconditions", "Invariants", "Violation behavior")
        for label in labels:
            matches = re.findall(rf"(?m)^\*\*{re.escape(label)}:\*\*[ \t]*(\S.*)$", scope)
            if len(matches) != 1:
                findings.append(
                    _ac_finding(path, f"contract requires one non-empty '**{label}:**' field")
                )
        selector = re.search(r"(?m)^\*\*Schema:\*\*[ \t]*(\S.*?)[ \t]*$", scope)
        if selector is None:
            findings.append(_ac_finding(path, "contract missing required Schema field"))
        elif selector.group(1).strip() == "inline":
            tail = scope[selector.end() :]
            if not re.match(r"\s*```json[ \t]*\n", tail):
                findings.append(
                    _ac_finding(path, "contract inline Schema requires a following json fence")
                )
        else:
            reference = re.fullmatch(r'reference path="([^"\\]+)"', selector.group(1).strip())
            if reference is None:
                findings.append(_ac_finding(path, "contract has a malformed Schema selector"))
            else:
                root = _detect_repo_root(path.parent)
                if root is None:
                    findings.append(
                        _ac_finding(path, "contract schema path requires a repository root")
                    )
                elif not (root / reference.group(1)).is_file():
                    findings.append(
                        _ac_finding(
                            path, f"contract schema path '{reference.group(1)}' does not exist"
                        )
                    )
    return findings


def check_ac_format_schemas(path: Path, raw: str) -> list[ValidationFinding]:
    """Validate explicitly marked AC scopes; unmarked text remains legacy EARS."""
    findings: list[ValidationFinding] = []
    seen_ids: set[str] = set()
    active: tuple[str, dict[str, str], int, str] | None = None
    scan_text = _mask_markdown_code(raw)
    for match in _AC_COMMENT_RE.finditer(scan_text):
        content = match.group(1)
        if content.lstrip().startswith("ac-format:"):
            parsed = _AC_OPEN_RE.fullmatch(content)
            if parsed is None:
                findings.append(_ac_finding(path, "malformed ac-format marker"))
                continue
            if active is not None:
                findings.append(
                    _ac_finding(path, f"unclosed ac-format marker '{active[3]}' (nested scope)")
                )
            attrs: dict[str, str] = {}
            duplicate = None
            for attr in _AC_ATTR_RE.finditer(parsed.group("attrs")):
                key, raw_value = attr.groups()
                if key in attrs:
                    duplicate = key
                attrs[key] = raw_value.replace(r"\"", '"').replace(r"\\", "\\")
            if duplicate is not None:
                findings.append(_ac_finding(path, f"duplicate attribute key '{duplicate}'"))
            value = parsed.group("value")
            if value not in _AC_FORMATS:
                findings.append(_ac_finding(path, f"rejected ac-format value '{value}'"))
            active = (value, attrs, match.end(), f"ac-format: {value}")
        elif content.strip() == "/ac-format" and active is not None:
            value, attrs, start, _marker = active
            if value in _AC_FORMATS:
                identifier = attrs.get("id", "").strip()
                if identifier:
                    if identifier in seen_ids:
                        findings.append(_ac_finding(path, f"duplicate AC ID '{identifier}'"))
                    seen_ids.add(identifier)
                findings.extend(_validate_ac_scope(path, value, attrs, raw[start : match.start()]))
            active = None
    if active is not None:
        findings.append(_ac_finding(path, f"unclosed ac-format marker '{active[3]}'"))
    return findings


_YAML_FRONTMATTER_RE = re.compile(r"^---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)


def check_frontmatter_yaml(path: Path, raw: str) -> list[ValidationFinding]:
    """Validate that a document's YAML frontmatter block parses cleanly as a mapping."""
    match = _YAML_FRONTMATTER_RE.match(raw)
    if not match:
        return []
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        detail = str(exc).splitlines()[0]
        return [
            ValidationFinding(
                "ERROR",
                f"InvalidYAMLFrontmatter: {path}: {detail}",
            )
        ]
    if parsed is not None and not isinstance(parsed, dict):
        return [
            ValidationFinding(
                "ERROR",
                f"InvalidYAMLFrontmatter: {path}: frontmatter must be a YAML mapping, "
                f"got {type(parsed).__name__}",
            )
        ]
    return []


def _citation_scope_text(raw: str, regions: list) -> str:
    """Concatenate the non-immutable region contents for the CitationIntegrity sweep.

    TASK-0: immutable regions (``appendix_research_prompt``, ``context``,
    ``appendix_evidence``, ``appendix_reviewer_prompt``) hold quoted prompts / verbatim
    evidence — including the canonical ``<grounding_instructions>`` anchor with its
    illustrative ``[VERIFIABLE]``/``[^N]`` examples — and are NOT the doc's own claims,
    so they are excluded. Fence-stripping inside ``check_doc_citation_integrity`` is the
    second layer; together they mirror what the in-graph gate sees (the synthesized body).
    """
    lines = raw.splitlines(keepends=True)
    parts: list[str] = []
    for r in regions:
        if r.kind.value == "immutable":
            continue
        parts.append("".join(lines[r.content_start_line - 1 : r.close_line - 1]))
    return "\n".join(parts)


def _validate_one(
    path: Path,
    *,
    strict: bool = False,
    prior_content: str | None = ...,
    canonical_source: Path | None = None,
) -> list[ValidationFinding]:
    """Validate a single doc. Returns a list of findings.

    Auxiliary files (no YAML frontmatter, or `category:` not in the registry)
    are silently skipped — they're not doc-contract targets. Matches the
    migrator's skip_no_frontmatter + skip_unknown_kind behavior so the two
    tools never disagree about which files the contract governs.

    Args:
        path:          Path to the doc to validate.
        strict:        Promote MissingTemplateVersion warnings to errors.
        prior_content: Content of the prior ambiguous_items region for cross-run
                       preservation check (AD-5). Pass `None` to skip the check.
                       Sentinel `...` (default) triggers git read from HEAD.
                       Pass a string directly in tests (dependency injection).
    """
    findings: list[ValidationFinding] = []
    if not path.exists():
        return [ValidationFinding("ERROR", f"{path} not found.")]
    if path.suffix != ".md":
        return [ValidationFinding("ERROR", f"{path} is not a .md file.")]

    raw = path.read_text(encoding="utf-8")
    ac_findings = check_ac_format_schemas(path, raw)

    if not raw.startswith("---"):
        # No frontmatter → auxiliary file (mirrors migrator's skip_no_frontmatter)
        return ac_findings

    yaml_findings = check_frontmatter_yaml(path, raw)

    from aido.doc_contract import known_kinds

    fm = extract_frontmatter(raw) or {}
    kind = fm.get("category")
    if not kind or kind not in known_kinds():
        # No category field, or category not in the registry — auxiliary doc
        # (knowledge docs, operations, test, analysis, guide, etc.).
        # Consistent with migrator's skip_unknown_kind behavior.
        return (
            ac_findings
            + yaml_findings
            + check_ac_rules_sync(path, raw, canonical_source=canonical_source)
            + check_ac_rigor_sync(path, raw, canonical_source=canonical_source)
            + check_bugfix_rules_sync(path, raw)
        )

    if not has_markers(path):
        registry = get_registry_for_doc(raw)
        if registry.regions == {"body": RegionKind.REPLACEABLE} and not registry.patterns:
            # Goal documents are one-shot, whole-document artifacts. Their canonical
            # STUB deliberately has no markers, while the single body registry entry
            # preserves the mutation contract without inventing marker syntax.
            combined = ac_findings + yaml_findings
            if not any(f.severity == "ERROR" for f in combined):
                print(
                    f"{path}: OK (template_version={kind}-{CURRENT_VERSION}, "
                    "1 whole-document region, kinds: ['replaceable'])"
                )
            return combined
        # Phase 4 hard cutover is in effect — marker-less docs are ERRORs.
        return (
            ac_findings
            + yaml_findings
            + [
                ValidationFinding(
                    "ERROR",
                    f"No doc region markers found. Run: aido migrate-doc {path}",
                )
            ]
        )

    # Parse + check structural integrity
    try:
        regions = parse_regions(raw)
    except MalformedMarker as e:
        return yaml_findings + [ValidationFinding("ERROR", f"MalformedMarker: {e}")]
    except MissingClosingMarker as e:
        return yaml_findings + [ValidationFinding("ERROR", f"MissingClosingMarker: {e}")]
    except MismatchedRegionName as e:
        return yaml_findings + [ValidationFinding("ERROR", f"MismatchedRegionName: {e}")]
    except NestedRegionError as e:
        return yaml_findings + [ValidationFinding("ERROR", f"NestedRegionError: {e}")]

    findings.extend(yaml_findings)

    # template_version handling
    fm = extract_frontmatter(raw) or {}
    declared = fm.get("template_version")
    if not declared:
        # Soft warning per design (Phase 4 cutover later promotes to error)
        sev = "ERROR" if strict else "WARNING"
        findings.append(
            ValidationFinding(sev, f"MissingTemplateVersion: add via: aido migrate-doc {path}")
        )
    else:
        try:
            get_registry_for_doc(raw)
        except UnknownTemplateVersion as e:
            findings.append(ValidationFinding("ERROR", f"UnknownTemplateVersion: {e}"))
        except DocKindUnknown as e:
            findings.append(ValidationFinding("ERROR", f"DocKindUnknown: {e}"))

    # AD-5 (b): cross-run ambiguous_items preservation check.
    # Only runs on docs that have an ambiguous_items region (research kind).
    if not any(f.severity == "ERROR" for f in findings):
        ambiguous_region = next((r for r in regions if r.name == "ambiguous_items"), None)
        if ambiguous_region is not None:
            # Resolve prior_content: sentinel → git read; None → skip; string → use directly.
            if prior_content is ...:
                pc = _read_prior_region_content(path, "ambiguous_items")
            else:
                pc = prior_content  # injected by caller (tests or explicit override)
            if pc is not None:
                current_lines = raw.splitlines(keepends=True)
                current_amb = "".join(
                    current_lines[
                        ambiguous_region.content_start_line - 1 : ambiguous_region.close_line - 1
                    ]
                )
                findings.extend(check_ambiguous_items_preservation(pc, current_amb, path))

    # TASK-0 T-06: inline AC-rules reminder ⇄ canonical sync (no-op unless the
    # doc carries an ac-rules:mirror block).
    findings.extend(ac_findings)
    findings.extend(check_ac_rules_sync(path, raw, canonical_source=canonical_source))
    findings.extend(check_ac_rigor_sync(path, raw, canonical_source=canonical_source))
    findings.extend(check_bugfix_rules_sync(path, raw))

    # TASK-0 T-04b: cross-kind footnote-integrity sweep (D5). Integrity-only (no
    # provenance ledger, no NLI); opt-in by footnote-definition presence so any
    # citation-bearing kind (design/plan/audit/research) is checked, not just
    # graph-generated research docs.
    from aido.nodes.citation_format import check_doc_citation_integrity

    # TASK-0: scope to replaceable/append-only regions (exclude the immutable
    # prompt/evidence appendices) so the canonical grounding anchor isn't mis-linted.
    citation_scope = _citation_scope_text(raw, regions)
    for issue in check_doc_citation_integrity(citation_scope):
        findings.append(ValidationFinding("ERROR", f"CitationIntegrity: {issue}"))

    # Print OK summary line when no errors
    if not any(f.severity == "ERROR" for f in findings):
        kinds_seen = sorted({r.kind.value for r in regions})
        version_str = declared or f"unknown-{CURRENT_VERSION}"
        print(
            f"{path}: OK (template_version={version_str}, "
            f"{len(regions)} regions, kinds: {kinds_seen})"
        )

    return findings


def cmd_validate_doc(args: argparse.Namespace) -> int:
    """`aido validate-doc [--strict] <path>`."""
    findings = _validate_one(Path(args.path), strict=args.strict)
    errors = sum(1 for f in findings if f.severity == "ERROR")
    warnings = sum(1 for f in findings if f.severity == "WARNING")
    for f in findings:
        print(
            f"{f.severity}: {f.message}", file=sys.stderr if f.severity == "ERROR" else sys.stdout
        )
    if errors:
        return 1
    if warnings:
        pass
    return 0


def cmd_validate_docs(args: argparse.Namespace) -> int:
    """`aido validate-docs [--strict] [--fail-fast] <dir>`."""
    root = Path(args.dir)
    if not root.exists():
        return 1
    if not root.is_dir():
        return 1

    n_ok = n_fail = n_warn = 0
    total = 0
    all_findings: list[tuple[Path, list[ValidationFinding]]] = []

    for md in sorted(root.rglob("*.md")):
        total += 1
        findings = _validate_one(md, strict=args.strict)
        errors = sum(1 for f in findings if f.severity == "ERROR")
        warnings = sum(1 for f in findings if f.severity == "WARNING")
        if errors:
            n_fail += 1
            print(f"{md}: FAIL ({errors} errors, {warnings} warnings)", file=sys.stderr)
            for f in findings:
                print(f"  {f.severity}: {f.message}", file=sys.stderr)
            all_findings.append((md, findings))
            if args.fail_fast:
                break
        else:
            n_ok += 1
            if warnings:
                n_warn += 1
                for f in findings:
                    print(f"  WARNING: {f.message}")

    print(
        f"\nValidated {total} docs: {n_ok} OK, {n_fail} FAIL, {n_warn} with warnings.",
        file=sys.stderr if n_fail else sys.stdout,
    )
    return 1 if n_fail else 0


# ---------------------------------------------------------------------------
# `aido sync-ac-rules`
# ---------------------------------------------------------------------------


def _default_ac_rules_canonical() -> Path:
    """Return the live ai-harness canonical source, never a bundled fallback."""
    resolved = resolve_canonical(
        "procedures/task-authoring-standards.md",
        start=Path.cwd(),
        mode="working-tree",
        allow_package_fallback=False,
    )
    with resolved.as_file() as path:
        # Working-tree resolution (and no package fallback) guarantees a stable
        # ai-harness filesystem path rather than a temporary package resource.
        return path


def _read_ac_rules_canonical(source: Path) -> str:
    """Read the current AC-rules canonical block from an explicit source file."""
    canonical = _extract_marked_block(source.read_text(encoding="utf-8"), "canonical")
    if canonical is None:
        raise ValueError(f"{source} has no doc:ac-rules:canonical block.")
    return canonical


def _sync_ac_rules_file(
    path: Path, *, canonical_source: Path, canonical: str, apply: bool
) -> tuple[str, str | None]:
    """Sync one AC-rules mirror, validating and rolling back failed writes."""
    raw = path.read_text(encoding="utf-8")
    mirror = _extract_marked_block(raw, "mirror")
    if mirror is None:
        return "skip", None
    if mirror == canonical:
        return "already_synced", None
    updated = _replace_marked_block(raw, "mirror", canonical)
    assert updated is not None  # established by _extract_marked_block above
    if not apply:
        return "would_sync", None

    path.write_text(updated, encoding="utf-8")
    findings = _validate_one(path, canonical_source=canonical_source)
    errors = [finding for finding in findings if finding.severity == "ERROR"]
    if errors:
        path.write_text(raw, encoding="utf-8")
        return "error", "; ".join(finding.message for finding in errors)
    return "synced", None


def cmd_sync_ac_rules(args: argparse.Namespace) -> int:
    """`aido sync-ac-rules [--dry-run | --apply] [--canonical-source] [--base-dir]`."""
    base = Path(args.base_dir).expanduser().resolve()
    if not base.is_dir():
        print(f"ERROR: base dir {base} does not exist or is not a directory.", file=sys.stderr)
        return 1
    try:
        canonical_source = (
            Path(args.canonical_source).expanduser().resolve()
            if args.canonical_source
            else _default_ac_rules_canonical()
        )
        canonical = _read_ac_rules_canonical(canonical_source)
    except (CanonicalResourceError, OSError, UnicodeError, ValueError) as exc:
        print(f"ERROR: cannot read AC-rules canonical source: {exc}", file=sys.stderr)
        return 1

    counts = {"would_sync": 0, "synced": 0, "already_synced": 0, "error": 0}
    for project in sorted(base.iterdir()):
        if not project.is_dir() or not any((project / m).exists() for m in _BLAST_RADIUS_MARKERS):
            continue
        for path in sorted(project.rglob("*.md")):
            status, message = _sync_ac_rules_file(
                path, canonical_source=canonical_source, canonical=canonical, apply=args.apply
            )
            if status == "skip":
                continue
            counts[status] += 1
            if status == "would_sync":
                print(f"[DRY RUN] would sync {path}")
            elif status == "synced":
                print(f"Synced {path}")
            elif status == "already_synced":
                print(f"[SKIP] {path}: already synced")
            else:
                print(
                    f"ERROR: {path}: validation failed after sync; restored original: {message}",
                    file=sys.stderr,
                )

    action = "synced" if args.apply else "would change"
    print(
        f"AC-rules sync: {counts['synced'] if args.apply else counts['would_sync']} {action}, "
        f"{counts['already_synced']} already synced, {counts['error']} errors."
    )
    if not args.apply:
        print("Dry run — re-run with --apply to write changes.")
    return 1 if counts["error"] else 0


# ---------------------------------------------------------------------------
# `aido migrate-doc` / migrate-docs / migrate-all-projects
# ---------------------------------------------------------------------------


_PRE_COMMIT_HOOK = """\
#!/usr/bin/env bash
# aido structured-doc pre-commit hook — auto-installed by aido migrate-doc(s).
# Validates region markers on every staged *.md under docs/ before commit.
set -euo pipefail

if [[ "${SKIP_AIDO_VALIDATE:-0}" == "1" ]]; then
    echo "aido: SKIP_AIDO_VALIDATE=1 — skipping doc validation."
    exit 0
fi

command -v aido >/dev/null 2>&1 || { echo "aido not found; skipping doc validation"; exit 0; }

staged_docs=$(git diff --cached --name-only --diff-filter=ACM | grep '^docs/.*\\.md$' || true)

if [[ -z "$staged_docs" ]]; then
    exit 0
fi

echo "aido: validating staged docs..."
failed=0
for doc in $staged_docs; do
    if ! aido validate-doc "$doc"; then
        echo "  FAIL: $doc"
        failed=1
    fi
done

if [[ $failed -ne 0 ]]; then
    echo "aido: pre-commit validation failed. Fix the above errors, then re-commit."
    echo "      To skip for this commit only: SKIP_AIDO_VALIDATE=1 git commit"
    exit 1
fi

echo "aido: all staged docs pass validation."
"""

_HOOK_MARKER = "# aido structured-doc pre-commit hook"


def install_pre_commit_hook(repo_root: Path) -> tuple[bool, str]:
    """Install the aido pre-commit hook at <repo>/.githooks/pre-commit.

    Returns (installed, message). `installed=False` means the hook was already
    present (no-op).
    """
    hook_dir = repo_root / ".githooks"
    hook_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hook_dir / "pre-commit"
    if hook_path.exists():
        existing = hook_path.read_text(encoding="utf-8")
        if _HOOK_MARKER in existing:
            return False, "hook already installed"
        return (
            False,
            f"existing pre-commit hook at {hook_path} is not aido-managed; not overwritten",
        )
    hook_path.write_text(_PRE_COMMIT_HOOK, encoding="utf-8")
    hook_path.chmod(0o755)
    return True, f"Installed aido validate pre-commit hook at {hook_path}."


def _detect_kind(raw: str) -> str | None:
    fm = extract_frontmatter(raw) or {}
    return fm.get("category")


# TASK-0: the appendix_provenance region block (research-1.1.0). Inserted by
# _build_research_markers (fresh migration) and _upgrade_research_to_1_1_0
# (in-place upgrade of an already-markered 1.0.0 doc).
_PROVENANCE_REGION_BLOCK = (
    '<!-- doc:region name="appendix_provenance" kind="replaceable" -->\n\n'
    "## Appendix: Provenance Ledger\n\n"
    "(none yet — auto-populated at commit from the validated provenance ledger)\n\n"
    '<!-- /doc:region name="appendix_provenance" -->\n\n'
)


def _upgrade_research_to_1_1_0(raw: str) -> tuple[str, str]:
    """Upgrade an already-markered research-1.0.0 doc to 1.1.0 in place.

    Inserts the ``appendix_provenance`` region immediately before the
    ``run_history`` open marker and bumps ``template_version`` to research-1.1.0.
    Idempotent: returns ("", reason) if the region is already present.
    """
    if 'name="appendix_provenance"' in raw:
        return "", "already at research-1.1.0 (appendix_provenance present)"
    marker = '<!-- doc:region name="run_history"'
    idx = raw.find(marker)
    if idx < 0:
        return "", "run_history region marker not found — cannot place provenance region"
    new_raw = raw[:idx] + _PROVENANCE_REGION_BLOCK + raw[idx:]
    # Bump template_version (research-1.0.0 → research-1.1.0); add if absent.
    if "research-1.0.0" in new_raw:
        new_raw = new_raw.replace("research-1.0.0", "research-1.1.0", 1)
    return new_raw, "upgraded research-1.0.0 → 1.1.0 (added appendix_provenance)"


def _build_research_markers(raw: str) -> tuple[str, str]:
    """Best-effort wrap a research doc with markers.

    Strategy: identify Context / Body / Appendix / Run History sections by H2
    headers, wrap each in the appropriate region marker, insert
    ambiguous_items between body and appendix. Sets template_version
    to research-1.0.0 if absent.

    Lenient about layout — handles 3 shapes:
      (1) Full canonical: ## Context + body + ## Appendix: + ## Run History
      (2) No-Context: everything before ## Appendix: becomes body; context
          region created empty with a "(none)" placeholder.
      (3) No-Appendix: entire post-frontmatter becomes body; appendix region
          created empty with a "[Original prompt not recorded]" placeholder
          and ambiguous_items/run_history regions appended.

    Returns (new_raw, message). The only hard rejection is non-research kind.
    """
    if "category: research" not in raw and "category:research" not in raw:
        return "", "doc is not category: research"

    lines = raw.splitlines(keepends=True)
    fm_end = -1
    for i, ln in enumerate(lines):
        if i > 0 and ln.strip() == "---":
            fm_end = i + 1
            break
    if fm_end < 0:
        return "", "Frontmatter end not found"

    # Frontmatter: ensure template_version present
    fm_text = "".join(lines[:fm_end])
    if "template_version" not in fm_text:
        fm_block = lines[: fm_end - 1]
        fm_block.append('template_version: "research-1.1.0"\n')
        fm_block.append(lines[fm_end - 1])
        lines = fm_block + lines[fm_end:]
        fm_end += 1

    body = "".join(lines[fm_end:])

    def _fence_spans(text: str) -> list[tuple[int, int]]:
        """Return (start, end) byte-offset pairs for every fenced code block in text.

        A fence is a line whose stripped content starts with ``` or ~~~.  The
        opening fence determines the fence character and minimum run length; a
        closing fence is the same character repeated at least as many times with
        no trailing info string.  Unclosed fences extend to end-of-text.
        """
        spans: list[tuple[int, int]] = []
        fence_re = re.compile(r"^(```+|~~~+)(\S.*)?$", re.MULTILINE)
        pos = 0
        text_len = len(text)
        while pos < text_len:
            opener = fence_re.search(text, pos)
            if opener is None:
                break
            fence_chars = opener.group(1)[0]  # '`' or '~'
            fence_len = len(opener.group(1))
            close_re = re.compile(rf"^{re.escape(fence_chars)}{{{fence_len},}}$", re.MULTILINE)
            closer = close_re.search(text, opener.end())
            end = closer.end() if closer else text_len
            spans.append((opener.start(), end))
            pos = end
        return spans

    _fenced = _fence_spans(body)

    def _in_fence(offset: int) -> bool:
        return any(start <= offset < end for start, end in _fenced)

    def _find(pattern: str) -> int:
        for m in re.finditer(rf"^{re.escape(pattern)}", body, re.MULTILINE):
            if not _in_fence(m.start()):
                return m.start()
        return -1

    context_start = _find("## Context")
    if context_start < 0:
        context_start = _find("## Background")
    appendix_start = _find("## Appendix:")
    if appendix_start < 0:
        appendix_start = _find("## Appendix")
    run_history_start = _find("## Run History")

    # Determine body/appendix span — handle 3 shapes
    if context_start >= 0:
        # Body starts at first H2 after Context
        body_search_start = body.find("\n## ", context_start + 1)
        body_start = body_search_start + 1 if body_search_start >= 0 else len(body)
        context_text = body[context_start:body_start].rstrip("\n") + "\n"
    else:
        # No Context section — synthesize empty placeholder
        body_start = 0
        context_text = "## Context\n\n(none — context not recorded in original doc)\n"

    if appendix_start >= 0:
        body_end = appendix_start
        if run_history_start >= 0 and run_history_start < appendix_start:
            appendix_end = run_history_start
            appendix_text = body[appendix_start:appendix_end].rstrip("\n") + "\n"
        else:
            appendix_end = run_history_start if run_history_start > appendix_start else len(body)
            appendix_text = body[appendix_start:appendix_end].rstrip("\n") + "\n"
    else:
        # No Appendix section — body extends to Run History or EOF; synthesize
        # an empty appendix placeholder
        body_end = run_history_start if run_history_start >= 0 else len(body)
        appendix_text = (
            "## Appendix: Research Prompt\n\n[Original prompt not recorded in this doc]\n"
        )

    body_text = body[body_start:body_end].strip("\n") + "\n"
    pre_context_text = body[:context_start] if context_start >= 0 else ""

    parts: list[str] = []
    if pre_context_text.strip():
        parts.append(pre_context_text.strip("\n") + "\n\n")
    parts.append('<!-- doc:region name="context" kind="immutable" -->\n\n')
    parts.append(context_text.strip("\n") + "\n\n")
    parts.append('<!-- /doc:region name="context" -->\n\n')
    parts.append('<!-- doc:region name="body" kind="replaceable" -->\n\n')
    parts.append(body_text.strip("\n") + "\n\n")
    parts.append('<!-- /doc:region name="body" -->\n\n')
    parts.append('<!-- doc:region name="ambiguous_items" kind="replaceable" -->\n\n')
    parts.append("## Ambiguous Items from Auto-Remediation (Post-Run Review)\n\n")
    parts.append("(none yet — auto-populated by verify_and_remediate node)\n\n")
    parts.append('<!-- /doc:region name="ambiguous_items" -->\n\n')
    parts.append('<!-- doc:region name="appendix_research_prompt" kind="immutable" -->\n\n')
    parts.append(appendix_text.strip("\n") + "\n\n")
    parts.append('<!-- /doc:region name="appendix_research_prompt" -->\n\n')
    parts.append(_PROVENANCE_REGION_BLOCK)
    parts.append('<!-- doc:region name="run_history" kind="append_only" -->\n\n')
    if run_history_start >= 0:
        parts.append(body[run_history_start:].strip("\n") + "\n\n")
    else:
        parts.append("## Run History\n\n")
    parts.append('<!-- /doc:region name="run_history" -->\n')

    new_body = "".join(parts)
    new_raw = "".join(lines[:fm_end]).rstrip("\n") + "\n\n" + new_body

    # I-16 post-construction fence repair: if any region marker landed inside an
    # open fenced block, insert a closing ``` before it. We detect this by trying
    # parse_regions — if it raises MissingClosingMarker, repair and retry (up to 5x).
    from aido.doc_contract.exceptions import MissingClosingMarker as _MC
    from aido.doc_contract.region_writer import parse_regions as _pr

    for _ in range(5):
        try:
            _pr(new_raw)
            break  # parsed OK
        except _MC:
            # Insert a closing ``` immediately before the first region marker.
            new_raw = re.sub(
                r'(\n)(<!-- doc:region name=")',
                r"\1```\n\1\2",
                new_raw,
                count=1,
            )
        except Exception:  # noqa: BLE001
            break  # other errors not fixable by fence-closing

    return new_raw, "ok"


_GENERIC_KIND_PATTERN_SEEDS = {
    # Pattern registries cannot enumerate concrete names. Keep the historic
    # first audit round placeholder, but obtain its kind from the registry.
    "audit": ("round_1_findings",),
}


def _build_generic_kind_markers(raw: str, kind: str) -> tuple[str, str]:
    """Wrap a non-research doc with the registry's regions.

    Best-effort: the entire post-frontmatter body becomes the first
    REPLACEABLE region's content; subsequent regions get empty placeholders.
    Sets template_version to the current version for the kind if absent.

    For plan/design/audit/bug docs that already have headings matching the
    registry's region names (e.g. ## Overview, ## Decisions), we DO NOT try
    to slice them up — the operator should manually wrap regions on those
    docs. The lenient mode here gets the doc PAST Phase 4 hard-block; the
    operator can then move content into the right regions.
    """
    registry = load_registry(kind, current_version(kind))
    regions = [
        (name, resolve_kind(region_kind, None).value)
        for name, region_kind in registry.regions.items()
    ]
    for name in _GENERIC_KIND_PATTERN_SEEDS.get(kind, ()):
        region_kind = registry.lookup(name)
        if region_kind is not None:
            regions.append((name, resolve_kind(region_kind, None).value))
    if not regions:
        return "", f"no generic markers template for kind={kind}"
    # The original body must remain writer-editable. Most registries already
    # declare a replaceable region first, but preserve this invariant for all.
    first_replaceable = next(
        (index for index, (_, region_kind) in enumerate(regions) if region_kind == "replaceable"),
        None,
    )
    if first_replaceable is None:
        return "", f"no replaceable region in registry for kind={kind}"
    regions.insert(0, regions.pop(first_replaceable))

    lines = raw.splitlines(keepends=True)
    fm_end = -1
    for i, ln in enumerate(lines):
        if i > 0 and ln.strip() == "---":
            fm_end = i + 1
            break
    if fm_end < 0:
        return "", "Frontmatter end not found"

    fm_text = "".join(lines[:fm_end])
    if "template_version" not in fm_text:
        fm_block = lines[: fm_end - 1]
        fm_block.append(f'template_version: "{kind}-{current_version(kind)}"\n')
        fm_block.append(lines[fm_end - 1])
        lines = fm_block + lines[fm_end:]
        fm_end += 1

    body = "".join(lines[fm_end:]).strip("\n") + "\n"

    # First region holds the existing body; subsequent regions are empty stubs
    first_name, first_kind = regions[0]
    parts = [
        f'<!-- doc:region name="{first_name}" kind="{first_kind}" -->\n\n',
        body,
        "\n",
        f'<!-- /doc:region name="{first_name}" -->\n\n',
    ]
    for name, region_kind in regions[1:]:
        parts.append(f'<!-- doc:region name="{name}" kind="{region_kind}" -->\n\n')
        parts.append("(empty — populated as work progresses)\n\n")
        parts.append(f'<!-- /doc:region name="{name}" -->\n\n')

    new_raw = "".join(lines[:fm_end]).rstrip("\n") + "\n\n" + "".join(parts).rstrip("\n") + "\n"
    return new_raw, "ok"


def _migrate_one(path: Path, *, apply: bool) -> tuple[str, str | None]:
    """Migrate a single doc. Returns (status, diff_or_message).

    status is one of: "migrated" / "skip_non_standard" / "already_migrated" /
                       "skip_no_frontmatter" / "skip_unknown_kind" / "error".

    Docs without a YAML frontmatter block (no `---` opener) are treated as
    auxiliary files (READMEs, auto-generated citation reports, etc.) and
    skipped quietly rather than errored — they're not doc-contract targets.
    """
    if not path.exists():
        return "error", f"{path} not found"

    raw = path.read_text(encoding="utf-8")
    if has_markers(path):
        # TASK-0: research-1.0.0 → 1.1.0 upgrade adds the appendix_provenance
        # region to docs that already have markers (skipped by the wrap path).
        if _detect_kind(raw) == "research" and 'name="appendix_provenance"' not in raw:
            new_raw, msg = _upgrade_research_to_1_1_0(raw)
            if new_raw:
                if apply:
                    path.write_text(new_raw, encoding="utf-8")
                    return "migrated", msg
                diff = "".join(
                    difflib.unified_diff(
                        raw.splitlines(keepends=True),
                        new_raw.splitlines(keepends=True),
                        fromfile=str(path),
                        tofile=str(path) + " (upgraded)",
                    )
                )
                return "migrated", diff
        return "already_migrated", "already has aido region markers"

    # TASK-0: docs still on the retired `aido:region` tag name are NOT
    # marker-less — has_markers() only recognizes the current `doc:region`
    # tag, so without this branch they fall through to the template-driven
    # wrap-and-stub path below, which ignores their real content and
    # fabricates brand-new empty regions instead of renaming what's there.
    if has_retired_markers(raw):
        new_raw = rename_retired_markers(raw)
        try:
            parse_regions(new_raw)
        except (
            MalformedMarker,
            MissingClosingMarker,
            MismatchedRegionName,
            NestedRegionError,
        ) as e:
            return "error", f"retired-marker rename produced invalid markers: {e}"
        if apply:
            path.write_text(new_raw, encoding="utf-8")
            return "migrated", "renamed retired aido:region markers to doc:region"
        diff = "".join(
            difflib.unified_diff(
                raw.splitlines(keepends=True),
                new_raw.splitlines(keepends=True),
                fromfile=str(path),
                tofile=str(path) + " (migrated)",
            )
        )
        return "migrated", diff

    if not raw.startswith("---"):
        return "skip_no_frontmatter", "no YAML frontmatter — auxiliary file"

    kind = _detect_kind(raw)
    if kind is None:
        # No `category:` field — doc has frontmatter but is not yet categorized.
        # Treat the same as unknown-kind: skip silently rather than erroring.
        return (
            "skip_unknown_kind",
            "no 'category:' field in frontmatter — add category to enable migration",
        )

    if kind == "research":
        new_raw, msg = _build_research_markers(raw)
    elif kind in known_kinds():
        new_raw, msg = _build_generic_kind_markers(raw, kind)
    else:
        return "skip_unknown_kind", f"kind={kind} not in registry — manual migration required"

    if not new_raw:
        return "skip_non_standard", msg

    if apply:
        path.write_text(new_raw, encoding="utf-8")
        return "migrated", f"added {new_raw.count('<!-- doc:region name=')} region markers"
    diff = "".join(
        difflib.unified_diff(
            raw.splitlines(keepends=True),
            new_raw.splitlines(keepends=True),
            fromfile=str(path),
            tofile=str(path) + " (migrated)",
        )
    )
    return "migrated", diff


def cmd_migrate_doc(args: argparse.Namespace) -> int:
    """`aido migrate-doc [--dry-run | --apply] <path>`."""
    path = Path(args.path)
    apply = args.apply
    status, msg = _migrate_one(path, apply=apply)
    if status == "error":
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    if status == "already_migrated":
        print(f"[SKIP] {path}: {msg}")
        return 0
    if status == "skip_non_standard":
        print(f"[SKIP] {path}: Non-standard layout — {msg}. Manual fix required.")
        return 0
    if status == "skip_unknown_kind":
        print(f"[SKIP] {path}: {msg}")
        return 0
    if status == "skip_no_frontmatter":
        print(f"[SKIP] {path}: {msg}")
        return 0
    # Migrated
    if apply:
        print(f"Migrated {path}: {msg}")
    else:
        print(msg)  # diff
        print("\n[DRY RUN] Run with --apply to write.")
    return 0


def cmd_migrate_docs(args: argparse.Namespace) -> int:
    """`aido migrate-docs [--dry-run | --apply] [--fail-fast] <dir>`."""
    root = Path(args.dir)
    if not root.exists() or not root.is_dir():
        print(f"ERROR: {root} not a directory.", file=sys.stderr)
        return 1
    apply = args.apply

    counts = {
        "migrated": 0,
        "skip_non_standard": 0,
        "already_migrated": 0,
        "skip_unknown_kind": 0,
        "skip_no_frontmatter": 0,
        "error": 0,
    }
    for md in sorted(root.rglob("*.md")):
        status, msg = _migrate_one(md, apply=apply)
        counts[status] = counts.get(status, 0) + 1
        if status == "error":
            print(f"ERROR: {md}: {msg}", file=sys.stderr)
            if args.fail_fast:
                break
        elif status == "skip_non_standard":
            print(f"[SKIP] {md}: Non-standard layout — {msg}")
        elif status == "skip_unknown_kind":
            print(f"[SKIP] {md}: {msg}")
        elif status == "skip_no_frontmatter":
            pass  # silent — auxiliary files are noise
        elif status == "already_migrated":
            print(f"[SKIP] {md}: {msg}")
        elif apply:
            print(f"Migrated {md}: {msg}")
        else:
            print(f"[DRY RUN] would migrate {md}")

    print(
        f"\nMigration summary: {counts['migrated']} migrated, "
        f"{counts['skip_non_standard']} skipped (non-standard layout), "
        f"{counts['already_migrated']} already migrated, "
        f"{counts['skip_unknown_kind']} skipped (unknown kind), "
        f"{counts['skip_no_frontmatter']} skipped (auxiliary, no frontmatter), "
        f"{counts['error']} errors."
    )
    if apply and counts["migrated"] > 0:
        repo_root = _detect_repo_root(root)
        if repo_root:
            installed, hook_msg = install_pre_commit_hook(repo_root)
            if installed:
                print(hook_msg)
            else:
                print(f".githooks/pre-commit: {hook_msg}")
    if not apply:
        print("\nDry run — re-run with --apply to write changes.")
    return 1 if counts["error"] else 0


def _detect_repo_root(start: Path) -> Path | None:
    import os
    import subprocess

    p = start.resolve()
    while p != p.parent:
        if (p / ".git").exists():
            env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
            try:
                result = subprocess.run(
                    ["git", "-C", str(p), "rev-parse", "--show-toplevel"],
                    capture_output=True,
                    text=True,
                    check=False,
                    env=env,
                )
            except OSError:
                pass
            else:
                if result.returncode == 0 and Path(result.stdout.strip()).resolve() == p:
                    return p
        p = p.parent
    return None


_BLAST_RADIUS_MARKERS = ("copier.yml", "aido.yaml", ".aido/config.yaml")


def cmd_migrate_all_projects(args: argparse.Namespace) -> int:
    """`aido migrate-all-projects [--dry-run | --apply] [--base-dir <dir>]`."""
    base = Path(args.base_dir).expanduser().resolve()
    if not base.exists():
        print(f"ERROR: base dir {base} does not exist.", file=sys.stderr)
        return 1
    apply = args.apply

    repo_count = repo_skipped = total_errors = 0
    for project in sorted(base.iterdir()):
        if not project.is_dir():
            continue
        if not any((project / m).exists() for m in _BLAST_RADIUS_MARKERS):
            print(f"[SKIP] {project}: not copier-linked or aido-aware — skipped")
            repo_skipped += 1
            continue
        docs_dir = project / "docs"
        if not docs_dir.exists():
            print(f"[SKIP] {project}: no docs/ directory")
            continue
        print(f"\n=== {project} ===")
        ns = argparse.Namespace(dir=str(docs_dir), apply=apply, fail_fast=False)
        rc = cmd_migrate_docs(ns)
        if rc != 0:
            total_errors += 1
        repo_count += 1

    print(
        f"\nAll-projects migration: {repo_count} repos processed, "
        f"{repo_skipped} repos skipped (not copier-linked), "
        f"{total_errors} repos with errors."
    )
    return 1 if total_errors else 0


# ---------------------------------------------------------------------------
# argparse registration
# ---------------------------------------------------------------------------


def cmd_citations_reformat(args: argparse.Namespace) -> int:
    """`aido citations reformat [--apply] <path>` (TASK-0 T-08, D10-c).

    Deterministic retrofit: APA-normalize the doc's sources, renumber footnotes to
    document order, and validate integrity. The semantic claim↔ref mapping (the D10-c
    sub-agent) is a separate step; this command does the deterministic structural core
    and reports any residual integrity issues (e.g. unmapped sources). Dry-run by default.
    """
    from aido.nodes.citation_format import reformat_doc

    path = Path(args.path)
    if not path.exists():
        print(f"{path}: not found")
        return 1
    new_text, issues = reformat_doc(path.read_text(encoding="utf-8"))
    if issues:
        print(f"{path}: citation reformat found {len(issues)} integrity issue(s):")
        for issue in issues:
            print(f"  - {issue}")
        return 1
    if args.apply:
        path.write_text(new_text, encoding="utf-8")
        print(f"{path}: reformatted (written).")
    else:
        print(f"{path}: reformat OK (dry-run; pass --apply to write).")
    return 0


def register_subparsers(subparsers: argparse._SubParsersAction) -> None:
    """Register the TASK-0 Phase 2 CLI commands on the given subparsers."""

    # aido stub create
    p_stub = subparsers.add_parser("stub", help="TASK-0: stub creation commands")
    stub_sub = p_stub.add_subparsers(dest="stub_command", required=True)
    p_stub_create = stub_sub.add_parser(
        "create",
        help="Create a new structured-doc stub from STUB.md.jinja",
    )
    p_stub_create.add_argument(
        "--kind",
        required=True,
        choices=valid_kinds(),
        help="Doc kind (research / plan / design / audit / bug / procedure)",
    )
    p_stub_create.add_argument("--title", required=True, help="Document title")
    p_stub_create.add_argument("--task", default=None, help="Internal task ID")
    p_stub_create.add_argument("--jira", default=None, help="Jira issue ID")
    p_stub_create.add_argument("--force", action="store_true", help="Overwrite existing file")
    p_stub_create.add_argument("path", help="Output file path")
    p_stub_create.set_defaults(func=cmd_stub_create)

    # aido validate-doc / validate-docs
    p_validate = subparsers.add_parser(
        "validate-doc", help="TASK-0: validate a single structured doc"
    )
    p_validate.add_argument("--strict", action="store_true", help="Promote warnings to errors")
    p_validate.add_argument("path", help="Path to the doc to validate")
    p_validate.set_defaults(func=cmd_validate_doc)

    p_validate_docs = subparsers.add_parser(
        "validate-docs", help="TASK-0: validate every *.md under a directory"
    )
    p_validate_docs.add_argument("--strict", action="store_true")
    p_validate_docs.add_argument("--fail-fast", action="store_true", help="Stop on first ERROR")
    p_validate_docs.add_argument("dir", help="Directory to validate recursively")
    p_validate_docs.set_defaults(func=cmd_validate_docs)

    p_sync_ac_rules = subparsers.add_parser(
        "sync-ac-rules",
        help="Sync doc:ac-rules:mirror blocks from the live canonical source",
    )
    p_sync_ac_rules.add_argument(
        "--apply", action="store_true", help="Write changes (default: dry-run)"
    )
    p_sync_ac_rules.add_argument("--dry-run", action="store_true", help="Report changes only")
    p_sync_ac_rules.add_argument(
        "--canonical-source",
        help=(
            "Canonical task-authoring-standards.md source (default: live ai-harness "
            "procedures/task-authoring-standards.md)"
        ),
    )
    p_sync_ac_rules.add_argument(
        "--base-dir",
        default=str(projects_root()),
        help="Fleet projects directory to scan (default: this machine's resolved projects root)",
    )
    p_sync_ac_rules.set_defaults(func=cmd_sync_ac_rules)

    # aido citations reformat (TASK-0 T-08)
    p_citations = subparsers.add_parser("citations", help="TASK-0: citation tooling")
    citations_sub = p_citations.add_subparsers(dest="citations_command", required=True)
    p_reformat = citations_sub.add_parser(
        "reformat", help="TASK-0: retrofit a doc's sources to the APA footnote standard"
    )
    p_reformat.add_argument("--apply", action="store_true", help="Write changes (default: dry-run)")
    p_reformat.add_argument("path", help="Path to the doc to reformat")
    p_reformat.set_defaults(func=cmd_citations_reformat)

    # aido migrate-doc / migrate-docs / migrate-all-projects
    p_migrate = subparsers.add_parser(
        "migrate-doc", help="TASK-0: migrate a single doc to doc:region markers"
    )
    p_migrate.add_argument("--apply", action="store_true", help="Write changes (default: dry-run)")
    p_migrate.add_argument(
        "--dry-run", action="store_true", help="Print diff without writing (default)"
    )
    p_migrate.add_argument("path", help="Path to the doc to migrate")
    p_migrate.set_defaults(func=cmd_migrate_doc)

    p_migrate_docs = subparsers.add_parser(
        "migrate-docs", help="TASK-0: migrate every *.md under a directory"
    )
    p_migrate_docs.add_argument(
        "--apply", action="store_true", help="Write changes (default: dry-run)"
    )
    p_migrate_docs.add_argument("--dry-run", action="store_true")
    p_migrate_docs.add_argument("--fail-fast", action="store_true")
    p_migrate_docs.add_argument("dir", help="Directory to migrate recursively")
    p_migrate_docs.set_defaults(func=cmd_migrate_docs)

    p_migrate_all = subparsers.add_parser(
        "migrate-all-projects",
        help=(
            "TASK-0: machine-wide sweep — migrate every copier-linked repo "
            "under --base-dir (default: this machine's resolved projects root)"
        ),
    )
    p_migrate_all.add_argument(
        "--apply", action="store_true", help="Write changes (default: dry-run)"
    )
    p_migrate_all.add_argument("--dry-run", action="store_true")
    p_migrate_all.add_argument(
        "--base-dir",
        default=str(projects_root()),
        help="Override the search root (default: this machine's resolved projects root)",
    )
    p_migrate_all.set_defaults(func=cmd_migrate_all_projects)
