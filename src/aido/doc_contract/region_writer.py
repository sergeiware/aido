"""Marker parser + write_region + update_frontmatter_field.

The writer is the single canonical entry point for mutating structured docs.

Marker syntax (D1):
    <!-- doc:region name="<name>" kind="<kind>" -->
    ...content...
    <!-- /doc:region name="<name>" -->

Parser rules (strict):
- Name charset:   ^[a-z][a-z0-9_]*$
- Attribute order: name first, kind second, then optional `verify`, `verify_model`,
  then any unknown attrs (forward-compat, ignored).
- Exactly one ASCII space between `<!--`, `doc:region`, and each attribute;
  no trailing whitespace before `-->`. Attribute values must be double-quoted.
- Closing marker echoes `name` only; `kind` is optional in closing (forward-compat,
  ignored if present). Mismatched name → MismatchedRegionName.
- Nesting is forbidden — a new opening before the previous close raises
  NestedRegionError.
- Region content that contains a literal `<!-- doc:region ... -->` string
  (i.e. a doc quoting marker syntax in its own findings) MUST NOT confuse the
  parser. We rely on line-level scanning of the OUTERMOST open region: once a
  region is open, the next line that closes it is the matching close, and any
  line that looks like an opening marker raises NestedRegionError.

Marker-less docs raise RegionMarkersAbsent — no legacy fallback. The design
doc speccd a phased rollout where Phases 1-3 fell through to the old
commit_report_node strategies, but the implementation ships all phases in
one stretch per the no-phase-boundary-refactors rule. Hard cutover from
Phase 1. The escalating fix message (single-doc → project → machine-wide)
tells callers which `aido migrate-*` command to run.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import structlog

from .exceptions import (
    DocKindUnknown,
    KindViolation,
    MalformedMarker,
    MismatchedRegionName,
    MissingClosingMarker,
    NestedRegionError,
    RefineGuardBlocked,
    RegionMarkersAbsent,
    RegionNotFound,
    UnknownTemplateVersion,
)
from .region_registry import (
    CURRENT_VERSION,
    RegionKind,
    RegionRegistry,
    WriteResult,
    load_registry,
    resolve_kind,
)

log = structlog.get_logger("aido.doc_contract.region_writer")


# ---------------------------------------------------------------------------
# Marker regexes
# ---------------------------------------------------------------------------

# Strict opening: <!-- doc:region name="X" kind="Y" [verify="..."] [verify_model="..."] [extra=...] -->
# The strict pattern enforces exactly-one-space, no extra whitespace, double-quoted attrs.
_NAME_CHARSET_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_OPEN_RE = re.compile(
    r'^<!-- doc:region name="(?P<name>[^"]+)" kind="(?P<kind>[^"]+)"'
    r'(?P<extra>(?: [a-z_][a-z0-9_]*="[^"]*")*) -->$'
)
# Closing: <!-- /doc:region name="X" --> (kind echoed is also accepted, ignored).
_CLOSE_RE = re.compile(
    r'^<!-- /doc:region name="(?P<name>[^"]+)"'
    r'(?: kind="[^"]+")?'
    r" -->$"
)
# Anything that LOOKS like an doc:region marker but doesn't match strict — used to
# detect malformed markers before they hide structural bugs.
_LOOSE_MARKER_RE = re.compile(r"<!--\s*/?doc:region\b")
_RETIRED_REGION_MARKER_RE = re.compile(r"<!--\s*/?aido:region\b")
# Strict retired-marker grammar (pre-TASK-0/TASK-0 tag name) — mirrors _OPEN_RE/
# _CLOSE_RE exactly except for the tag prefix, so a match can be renamed in place
# without touching name/kind/attrs/content.
_RETIRED_OPEN_RE = re.compile(
    r'^<!-- aido:region name="(?P<name>[^"]+)" kind="(?P<kind>[^"]+)"'
    r'(?P<extra>(?: [a-z_][a-z0-9_]*="[^"]*")*) -->$'
)
_RETIRED_CLOSE_RE = re.compile(
    r'^<!-- /aido:region name="(?P<name>[^"]+)"'
    r'(?: kind="[^"]+")?'
    r" -->$"
)

_KIND_BY_VALUE = {k.value: k for k in RegionKind}


@dataclass(frozen=True)
class ParsedRegion:
    """Parsed marker boundaries for a single region in a doc.

    Lines are 1-indexed. `content_start_line` is the first content line AFTER
    the opening marker; `content_end_line` is the last content line BEFORE the
    closing marker. `open_line` and `close_line` are the marker lines themselves.

    `extra_attrs` holds optional marker attributes (verify, verify_model, etc.)
    parsed from the opening marker (after kind), preserving order.
    """

    name: str
    kind: RegionKind
    open_line: int
    close_line: int
    content_start_line: int
    content_end_line: int
    extra_attrs: dict[str, str]


def _parse_extra_attrs(extra: str) -> dict[str, str]:
    """Parse the trailing attribute string after `kind="..."` into a dict.

    Input shape (already validated by _OPEN_RE): ' attr1="val1" attr2="val2"' or empty.
    """
    attrs: dict[str, str] = {}
    if not extra:
        return attrs
    for match in re.finditer(r' (?P<key>[a-z_][a-z0-9_]*)="(?P<val>[^"]*)"', extra):
        attrs[match.group("key")] = match.group("val")
    return attrs


_BACKTICK_FENCE_RE = re.compile(r"^(`{3,})(.*)$")


def _has_matching_nested_closer(
    lines: list[str],
    start_idx: int,
    current_depth: int,
    open_region_name: str | None,
) -> bool:
    depth = current_depth + 1
    for line in lines[start_idx:]:
        stripped = line.rstrip()
        if open_region_name is not None:
            close_match = _CLOSE_RE.match(stripped)
            if close_match and close_match.group("name") == open_region_name:
                return False
        fence_match = _BACKTICK_FENCE_RE.match(stripped)
        if not fence_match:
            continue
        ticks = len(fence_match.group(1))
        info = fence_match.group(2).strip()
        if ticks >= 4:
            continue
        if not info:
            depth -= 1
            if depth == 0:
                return True
        else:
            depth += 1
    return False


def parse_regions(raw: str) -> list[ParsedRegion]:
    """Parse all `<!-- doc:region ... -->` regions in a doc.

    Raises MalformedMarker / MissingClosingMarker / MismatchedRegionName /
    NestedRegionError on structural problems.

    Returns an empty list if the doc has no markers at all (callers decide
    whether that's a soft fallback or a Phase-4 hard error).

    Tolerance for marker-like content (TASK-0 audit F-01 + F-06):
    - Lines inside a fenced code block (``` ... ```) are content, not markers.
    - Lines inside a multi-line HTML comment block (`<!-- ... -->`) that
      doesn't open and close on the same line are commentary, not markers.
    - Lines containing backticks (inline code) are skipped from the
      malformed-marker check, since `<!-- doc:region ... -->` inside `` `` ``
      is documentation.
    """
    lines = raw.splitlines()
    regions: list[ParsedRegion] = []
    open_name: str | None = None
    open_kind: RegionKind | None = None
    open_line_no: int = -1
    open_extra: dict[str, str] = {}
    content_start: int = -1
    fence_stack: list[tuple[int, int]] = []
    swallowed_marker_line: int | None = None
    in_html_comment = False

    for i, line in enumerate(lines, start=1):
        stripped = line.rstrip()

        fence_match = _BACKTICK_FENCE_RE.match(stripped)
        if fence_match:
            ticks = len(fence_match.group(1))
            info = fence_match.group(2).strip()
            if not fence_stack:
                fence_stack.append((ticks, i))
            elif fence_stack[-1][0] >= 4:
                if not info and ticks >= fence_stack[-1][0]:
                    fence_stack.pop()
            elif not info and ticks >= 3:
                fence_stack.pop()
            elif ticks == 3 and info:
                if _has_matching_nested_closer(lines, i, len(fence_stack), open_name):
                    fence_stack.append((ticks, i))
                else:
                    fence_stack.pop()
            if not fence_stack:
                swallowed_marker_line = None
            continue

        in_fenced_block = bool(fence_stack)

        # Track multi-line HTML comment state — but NOT for actual doc:region
        # markers (which open and close on the same line). A line that contains
        # `<!--` without a matching `-->` opens a multi-line comment.
        if not in_fenced_block:
            has_open_html_comment = (
                "<!--" in stripped
                and not _OPEN_RE.match(stripped)
                and not _CLOSE_RE.match(stripped)
            )
            has_close_html_comment = "-->" in stripped
            if in_html_comment:
                if has_close_html_comment:
                    in_html_comment = False
                continue
            if has_open_html_comment and not has_close_html_comment:
                in_html_comment = True
                continue

        if in_fenced_block:
            if swallowed_marker_line is None and (
                _OPEN_RE.match(stripped) or _CLOSE_RE.match(stripped)
            ):
                swallowed_marker_line = i
            continue

        open_match = _OPEN_RE.match(stripped)
        close_match = _CLOSE_RE.match(stripped)

        if open_match:
            name = open_match.group("name")
            kind_str = open_match.group("kind")
            extra = open_match.group("extra")

            if not _NAME_CHARSET_RE.match(name):
                raise MalformedMarker(
                    f"line {i}: region name '{name}' must match ^[a-z][a-z0-9_]*$"
                )
            if kind_str not in _KIND_BY_VALUE:
                raise MalformedMarker(
                    f"line {i}: unknown kind '{kind_str}'. Valid kinds: {sorted(_KIND_BY_VALUE)}"
                )
            if open_name is not None:
                raise NestedRegionError(
                    f"line {i}: region '{name}' opened while '{open_name}' "
                    f"(opened at line {open_line_no}) is still open. Nesting not permitted."
                )

            open_name = name
            open_kind = _KIND_BY_VALUE[kind_str]
            open_line_no = i
            open_extra = _parse_extra_attrs(extra)
            content_start = i + 1
            continue

        if close_match:
            close_name = close_match.group("name")
            if open_name is None:
                raise MissingClosingMarker(
                    f"line {i}: stray closing marker for '{close_name}' with no matching open"
                )
            if close_name != open_name:
                raise MismatchedRegionName(
                    f"line {i}: closing 'name=\"{close_name}\"' does not match "
                    f"opening 'name=\"{open_name}\"' at line {open_line_no}"
                )
            assert open_kind is not None  # narrow type
            regions.append(
                ParsedRegion(
                    name=open_name,
                    kind=open_kind,
                    open_line=open_line_no,
                    close_line=i,
                    content_start_line=content_start,
                    content_end_line=i - 1,
                    extra_attrs=open_extra,
                )
            )
            open_name = None
            open_kind = None
            open_extra = {}
            open_line_no = -1
            content_start = -1
            continue

        # Catch malformed markers that LOOK like ours but fail strict parsing.
        # Exception: lines INSIDE an open region are content and may contain
        # quoted marker syntax (canary invariant) — skip the malformed check there.
        # Also skip lines that contain marker-like text quoted inside backticks
        # or other inline code (e.g. `<!-- doc:region ... -->` as documentation).
        # Outside any region AND not inside backticks — strict parser must match.
        # Tolerate marker-like strings inside HTML comment commentary blocks
        # (e.g. `<!-- ... about <!-- doc:region ... --> ... -->`) by checking
        # this looks like a standalone marker line, not a comment fragment.
        if (
            open_name is None
            and (_LOOSE_MARKER_RE.search(stripped) or _RETIRED_REGION_MARKER_RE.search(stripped))
            and "`" not in stripped
            and stripped.startswith("<!-- ")
            and (stripped.endswith(" -->") or "doc:region" in stripped or "aido:region" in stripped)
        ):
            raise MalformedMarker(
                f"line {i}: marker-like syntax does not match strict format. Got: {stripped!r}"
            )

    if open_name is not None:
        raise MissingClosingMarker(
            f"region '{open_name}' opened at line {open_line_no} has no closing marker"
        )

    if fence_stack and swallowed_marker_line is not None:
        raise MalformedMarker(
            f"line {fence_stack[0][1]}: unclosed fenced code block swallows region marker "
            f"at line {swallowed_marker_line}"
        )

    return regions


# ---------------------------------------------------------------------------
# Frontmatter helpers
# ---------------------------------------------------------------------------


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def extract_frontmatter(raw: str) -> dict[str, str] | None:
    """Return YAML frontmatter as a flat str→str dict, or None if absent.

    Lightweight YAML reader sufficient for top-level scalar fields
    (`title:`, `category:`, `status:`, `template_version:`, etc).
    Quoted strings and unquoted scalars supported; nested mappings/lists ignored.
    """
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return None
    block = match.group(1)
    fields: dict[str, str] = {}
    for line in block.splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        # Only top-level keys: must start at column 0.
        if line[0] in (" ", "\t"):
            continue
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or (
            val.startswith("'") and val.endswith("'")
        ):
            val = val[1:-1]
        fields[key.strip()] = val
    return fields


def get_doc_kind(raw: str, *, override: str | None = None) -> str:
    """Resolve the doc kind from explicit override or frontmatter `category:`.

    Raises DocKindUnknown if neither is available.
    """
    if override:
        return override
    fm = extract_frontmatter(raw)
    if fm is None or "category" not in fm:
        raise DocKindUnknown(
            "doc kind could not be determined: no override and no 'category:' in frontmatter"
        )
    return fm["category"]


def get_template_version(raw: str) -> str | None:
    """Return the doc's declared template_version, or None if absent."""
    fm = extract_frontmatter(raw)
    if fm is None:
        return None
    return fm.get("template_version")


def get_registry_for_doc(raw: str, *, doc_kind: str | None = None) -> RegionRegistry:
    """Resolve the registry to use for this doc based on (kind, template_version).

    If template_version is absent, assumes the current version (CURRENT_VERSION).
    Raises UnknownTemplateVersion if (kind, version) is unknown.
    """
    kind = get_doc_kind(raw, override=doc_kind)
    declared = get_template_version(raw)
    # Split on the LAST hyphen so hyphenated kinds resolve correctly:
    # "fable-prompt-1.0.0" -> version "1.0.0" (semver has no hyphens), not "prompt-1.0.0".
    version = declared.rsplit("-", 1)[1] if (declared and "-" in declared) else CURRENT_VERSION
    # Legacy/migrated docs sometimes have bare `1.0.0` instead of `<kind>-1.0.0`.
    # Accept either form for v1; the validator emits a warning.
    if declared and not declared.startswith(f"{kind}-") and "-" not in declared:
        version = declared
    return load_registry(kind, version)


# ---------------------------------------------------------------------------
# Atomic writer
# ---------------------------------------------------------------------------


def atomic_write(path: Path, content: str) -> int:
    """Write content via a `.tmp` sibling then os.replace(); return bytes written.

    The canary test verifies a truncated `.tmp` leaves the original file intact.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = content.encode("utf-8")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data)


# ---------------------------------------------------------------------------
# write_region — the single canonical writer
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# D17: refine merge primitive + regression guard
#
# The refine content-loss bug (an `aido research --refine` wholesale-overwriting a
# mature doc and silently dropping sections / footnote defs) is fixed in this
# layer — every doc kind benefits. Three pieces, all here + round_synthesis:
#   (d) guard      — _check_refine_guard: fail-loud on silent shrink/drop
#   (b)+(e) merge  — _merge_region: section supersede/append/preserve + footnote carry
#   (c) synthesis  — round_synthesis_node threads the existing inventory (separate file)
# ---------------------------------------------------------------------------

_FOOTNOTE_DEF_RE = re.compile(r"^\[\^([^\]]+)\]:", re.MULTILINE)
_SECTION_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")


def _frontmatter_indicates_stub(raw: str) -> bool:
    """True if a doc's frontmatter marks it as a fresh stub with no real content.

    TASK-0: authoritative, pattern-free signal. Checks the `status: stub`
    lifecycle field (the robust gate — flipped to `complete` by commit_report only
    AFTER the body write, so it holds across every write of a fresh run) and the
    legacy `stub: true` sentinel (set by create_stub). No body-text heuristics.
    """
    fm = extract_frontmatter(raw) or {}
    if str(fm.get("status", "")).strip().lower() == "stub":
        return True
    return fm.get("stub") in (True, "true", "yes", "1")


def _footnote_def_labels(body: str) -> set[str]:
    """Labels of every `[^N]:` footnote *definition* (not inline refs) in `body`."""
    return set(_footnote_def_lines(body))


_FOOTNOTE_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_FENCE_CLOSE_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*$")
_INLINE_CODE_SPAN_RE = re.compile(r"(`+)(?!`)([^\n]*?)(?<!`)\1(?!`)")
_FOOTNOTE_TOKEN_RE = re.compile(r"\[\^([^\]]+)\]")


def _source_identity(def_line: str) -> tuple[str, str]:
    body = re.sub(r"^\[\^[^\]]+\]:\s*", "", def_line).strip()
    match = _FOOTNOTE_URL_RE.search(body)
    if match:
        return ("url", match.group(0).rstrip(".,;:!?").lower())
    return ("text", " ".join(body.split()).lower())


def _footnote_def_lines(body: str) -> dict[str, str]:
    """Map footnote label → its first definition line (verbatim, no trailing newline)."""
    out: dict[str, str] = {}
    fence: str | None = None
    fence_len = 0
    for line in body.splitlines():
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(line)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                continue
            m = re.match(r"^\[\^([^\]]+)\]:", line)
            if m:
                out.setdefault(m.group(1), line)
        else:
            close_m = _FENCE_CLOSE_RE.match(line)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
    return out


def _remap_line_outside_code(line: str, remap: dict[str, str]) -> str:
    def _replace_segment(segment: str) -> str:
        return _FOOTNOTE_TOKEN_RE.sub(
            lambda m: f"[^{remap.get(m.group(1), m.group(1))}]",
            segment,
        )

    if "`" not in line:
        return _replace_segment(line)
    parts: list[str] = []
    pos = 0
    for match in _INLINE_CODE_SPAN_RE.finditer(line):
        parts.append(_replace_segment(line[pos : match.start()]))
        parts.append(match.group(0))
        pos = match.end()
    parts.append(_replace_segment(line[pos:]))
    return "".join(parts)


def _remap_colliding_footnotes(existing_body: str, new_body: str) -> str:
    """Remap colliding footnote labels in ``new_body`` so prior labels stay stable."""
    existing_defs = _footnote_def_lines(existing_body)
    new_defs = _footnote_def_lines(new_body)
    if not existing_defs or not new_defs:
        return new_body

    existing_by_identity: dict[tuple[str, str], str] = {}
    for lbl, line in existing_defs.items():
        existing_by_identity.setdefault(_source_identity(line), lbl)

    used_labels = set(existing_defs) | set(new_defs)
    next_num = max((int(lbl) for lbl in used_labels if lbl.isdigit()), default=0) + 1
    remap: dict[str, str] = {}

    for lbl, new_line in new_defs.items():
        if lbl not in existing_defs:
            continue
        new_id = _source_identity(new_line)
        existing_id = _source_identity(existing_defs[lbl])
        if new_id == existing_id:
            continue
        if new_id in existing_by_identity:
            remap[lbl] = existing_by_identity[new_id]
        else:
            while str(next_num) in used_labels:
                next_num += 1
            target = str(next_num)
            used_labels.add(target)
            next_num += 1
            remap[lbl] = target

    if not remap:
        return new_body

    out: list[str] = []
    fence: str | None = None
    fence_len = 0
    for line in new_body.splitlines(keepends=True):
        raw = line.rstrip("\n")
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                out.append(line)
            else:
                out.append(_remap_line_outside_code(line, remap))
        else:
            close_m = _FENCE_CLOSE_RE.match(raw)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
            out.append(line)
    return "".join(out)


def _section_has_body(section_text: str) -> bool:
    """True if a section (heading line + content) has any non-blank line beyond its heading.

    Used by the merge to refuse superseding real prior content with a header-only
    (empty) section — the TASK-0/148 empty-supersession guard.
    """
    return any(ln.strip() for ln in section_text.splitlines()[1:])


def _heading_titles(body: str) -> list[str]:
    """Titles of every `##`/`###` section heading in document order."""
    titles: list[str] = []
    for line in body.splitlines():
        m = _SECTION_HEADING_RE.match(line)
        if m:
            titles.append(m.group(2).strip())
    return titles


_STRAY_H1_RE = re.compile(r"^#\s+\S")
_QUESTION_HEADING_RE = re.compile(r"^(q\d+)(?:\b|[:.\s—–-])", re.IGNORECASE)


def _heading_match_key(title: str) -> str:
    cleaned = title.strip()
    q_match = _QUESTION_HEADING_RE.match(cleaned)
    if q_match:
        return q_match.group(1).lower()
    return re.sub(r"[\s:—–-]+", " ", cleaned.lower()).strip()


def _strip_stray_h1(text: str) -> str:
    out: list[str] = []
    fence: str | None = None
    fence_len = 0
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\n")
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                out.append(line)
                continue
            if _STRAY_H1_RE.match(raw):
                continue
        else:
            close_m = _FENCE_CLOSE_RE.match(raw)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
        out.append(line)
    return "".join(out)


def _extract_top_level_footnote_defs(text: str) -> tuple[str, dict[str, str]]:
    out: list[str] = []
    defs: dict[str, str] = {}
    fence: str | None = None
    fence_len = 0
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\n")
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                out.append(line)
                continue
            m = re.match(r"^\[\^([^\]]+)\]:", raw)
            if m:
                defs.setdefault(m.group(1), raw)
                continue
        else:
            close_m = _FENCE_CLOSE_RE.match(raw)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
        out.append(line)
    return "".join(out), defs


def _sort_footnote_labels(labels: list[str]) -> list[str]:
    return sorted(
        labels,
        key=lambda lbl: (0, int(lbl), "") if lbl.isdigit() else (1, 0, lbl),
    )


def _split_into_sections(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Split `body` into (preamble, [(heading_title, section_text), ...]).

    A section starts at a `##`/`###` heading and runs to the next heading or EOF;
    `section_text` includes its heading line. Content before the first heading is
    the preamble. The heading_title (text after the `#`s) is the supersede key.
    """
    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    cur: tuple[str, list[str]] | None = None
    fence: str | None = None
    fence_len = 0
    for line in body.splitlines(keepends=True):
        raw = line.rstrip("\n")
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                if cur is None:
                    preamble.append(line)
                else:
                    cur[1].append(line)
                continue
            m = _SECTION_HEADING_RE.match(raw)
            if m:
                if cur is not None:
                    sections.append(cur)
                cur = (m.group(2).strip(), [line])
                continue
        else:
            close_m = _FENCE_CLOSE_RE.match(raw)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
        if cur is None:
            preamble.append(line)
        else:
            cur[1].append(line)
    if cur is not None:
        sections.append(cur)
    return "".join(preamble), [(k, "".join(ls)) for k, ls in sections]


def _dedup_footnote_defs(text: str) -> str:
    """Drop duplicate `[^label]:` definition lines, keeping the first occurrence."""
    seen: set[str] = set()
    out: list[str] = []
    fence: str | None = None
    fence_len = 0
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\n")
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                out.append(line)
                continue
            m = re.match(r"^\[\^([^\]]+)\]:", line)
            if m:
                if m.group(1) in seen:
                    continue
                seen.add(m.group(1))
        else:
            close_m = _FENCE_CLOSE_RE.match(raw)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
        out.append(line)
    return "".join(out)


def _merge_region(existing_body: str, new_body: str) -> str:
    """Merge `new_body` into `existing_body` at section granularity (D17 b+e).

    Semantics (T-B2): match sections by `##`/`###` heading title — new content
    **supersedes** a same-heading section in place, **appends** brand-new headings,
    **preserves** existing sections the new body omitted. Then carry every existing
    `[^N]:` footnote definition forward (re-append any the merge dropped) and dedup
    definition lines — so a refine never orphans an inline `[^N]` ref or loses a
    source (T-B1 / e). Colliding labels in ``new_body`` that point at a different
    source are remapped before merging so prior footnote numbering stays stable.
    """
    new_body = _strip_stray_h1(new_body)
    new_body = _remap_colliding_footnotes(existing_body, new_body)
    pre_e, secs_e = _split_into_sections(existing_body)
    pre_n, secs_n = _split_into_sections(new_body)

    existing_non_sources = [(k, txt) for k, txt in secs_e if _heading_match_key(k) != "sources"]
    new_non_sources = [(k, txt) for k, txt in secs_n if _heading_match_key(k) != "sources"]
    existing_sources = [txt for k, txt in secs_e if _heading_match_key(k) == "sources"]
    new_sources = [txt for k, txt in secs_n if _heading_match_key(k) == "sources"]

    new_by_norm: dict[str, tuple[str, str]] = {}
    for k, txt in new_non_sources:
        new_by_norm[_heading_match_key(k)] = (k, txt)
    existing_norms = {_heading_match_key(k) for k, _ in existing_non_sources}

    parts: list[str] = []
    preamble = pre_n if pre_n.strip() else pre_e
    if preamble.strip():
        parts.append(preamble.strip("\n"))

    used: set[str] = set()
    for k, txt in existing_non_sources:
        norm = _heading_match_key(k)
        if norm in new_by_norm and (
            _section_has_body(new_by_norm[norm][1]) or not _section_has_body(txt)
        ):
            parts.append(new_by_norm[norm][1].strip("\n"))
            used.add(norm)
        elif norm in new_by_norm:
            parts.append(txt.strip("\n"))
            used.add(norm)
        else:
            parts.append(txt.strip("\n"))
    for k, txt in new_non_sources:
        norm = _heading_match_key(k)
        if norm not in existing_norms and norm not in used:
            parts.append(txt.strip("\n"))
            used.add(norm)

    prose_raw = "\n\n".join(p for p in parts if p.strip())
    prose_clean, prose_defs = _extract_top_level_footnote_defs(prose_raw)

    all_defs: dict[str, str] = {}
    for lbl, line in _footnote_def_lines(existing_body).items():
        all_defs[lbl] = line
    for lbl, line in prose_defs.items():
        all_defs.setdefault(lbl, line)
    for lbl, line in _footnote_def_lines(new_body).items():
        all_defs.setdefault(lbl, line)

    ordered_def_lines = [all_defs[lbl] for lbl in _sort_footnote_labels(list(all_defs))]
    has_sources_heading = bool(existing_sources or new_sources)

    out_parts: list[str] = []
    if prose_clean.strip():
        out_parts.append(re.sub(r"\n{3,}", "\n\n", prose_clean).strip("\n"))

    if has_sources_heading:
        sources_source = new_sources[-1] if new_sources else existing_sources[-1]
        sources_heading = sources_source.splitlines()[0].strip()
        sources_extra, _ = _extract_top_level_footnote_defs(
            "\n".join(sources_source.splitlines()[1:])
        )
        sources_lines = [sources_heading]
        if sources_extra.strip():
            sources_lines.append("")
            sources_lines.append(sources_extra.strip("\n"))
        if ordered_def_lines:
            sources_lines.append("")
            sources_lines.extend(ordered_def_lines)
        out_parts.append("\n".join(sources_lines))
    elif ordered_def_lines:
        out_parts.append("\n".join(ordered_def_lines))

    merged = "\n\n".join(p for p in out_parts if p.strip())
    merged = merged + "\n" if merged else merged
    return _dedup_footnote_defs(merged)


def merge_region_bodies(existing_body: str, new_body: str) -> str:
    """Public: section-granular augment-merge of `new_body` onto `existing_body` (D17 b+e).

    The refine source-of-truth merge primitive: new content supersedes a same-heading
    section in place, brand-new headings are appended, sections the new body omitted are
    preserved, a header-only new section never supersedes real prior content, and every
    existing footnote definition is carried forward (deduped). Used by the research-graph
    refine path (`round_synthesis_node`, TASK-0) so a refine augments the prior body
    structurally — the prior body is the base, never regenerated — instead of relying on
    a prompt instruction alone.
    """
    return _merge_region(existing_body, new_body)


def _refine_guard_message(
    path: Path, region_name: str, losses: list[str], max_shrink_pct: float
) -> str:
    bullets = "\n".join(f"  - {x}" for x in losses)
    return (
        f"RefineGuardBlocked: refine/update write to region '{region_name}' of {path} "
        f"would silently lose content:\n\n{bullets}\n\n"
        "This is the D17 regression guard — a refine should AUGMENT, not "
        "overwrite. To proceed:\n"
        "  - If this is legitimate condensation: re-run with allow_shrink / the\n"
        f"    `refine.shrink_guard` config disabled (current max_shrink_pct={max_shrink_pct:.0%}).\n"
        "  - Otherwise: use mode='merge' (preserves non-superseded sections + footnote\n"
        "    defs) or fix the synthesis so it preserves-or-supersedes existing content."
    )


def _check_refine_guard(
    existing_body: str,
    new_body: str,
    region_name: str,
    path: Path,
    *,
    max_shrink_pct: float,
) -> None:
    """Fail-loud (D17 d) if a refine/update/merge write would silently lose content.

    Blocks when, relative to the existing region body, the new body: (i) shrinks
    past `max_shrink_pct`, (ii) drops an existing `[^N]:` footnote definition, or
    (iii) drops an existing `##`/`###` section heading.

    This is a pure content-loss comparator: it assumes the caller has already
    decided the guard SHOULD run (i.e. there is real prior content to protect).
    The stub/first-write exemption lives in `write_region` via the authoritative
    `is_stub()` frontmatter signal, NOT via body-text pattern matching. An empty
    existing body trivially has nothing to lose.
    """
    if not existing_body.strip():
        return

    existing_len = len(existing_body.strip())
    new_len = len(new_body.strip())
    losses: list[str] = []

    if existing_len > 0 and new_len < existing_len * (1.0 - max_shrink_pct):
        shrink = 1.0 - (new_len / existing_len)
        losses.append(
            f"body shrinks {shrink:.0%} ({existing_len}→{new_len} chars; "
            f"threshold {max_shrink_pct:.0%})"
        )

    dropped_defs = sorted(_footnote_def_labels(existing_body) - _footnote_def_labels(new_body))
    if dropped_defs:
        shown = ", ".join(f"[^{d}]" for d in dropped_defs[:10])
        more = f" (+{len(dropped_defs) - 10} more)" if len(dropped_defs) > 10 else ""
        losses.append(f"drops {len(dropped_defs)} footnote definition(s): {shown}{more}")

    new_headings = {_heading_match_key(h) for h in _heading_titles(new_body)}
    dropped_headings = [
        h for h in _heading_titles(existing_body) if _heading_match_key(h) not in new_headings
    ]
    if dropped_headings:
        shown = "; ".join(dropped_headings[:10])
        more = f" (+{len(dropped_headings) - 10} more)" if len(dropped_headings) > 10 else ""
        losses.append(f"drops {len(dropped_headings)} section heading(s): {shown}{more}")

    if losses:
        raise RefineGuardBlocked(_refine_guard_message(path, region_name, losses, max_shrink_pct))


def write_region(
    doc_path: str | Path,
    region_name: str,
    content: str,
    *,
    mode: str | None = None,
    doc_kind: str | None = None,
    shrink_guard: bool = True,
    max_shrink_pct: float = 0.40,
    allow_shrink: bool = False,
) -> WriteResult:
    """Write `content` into the named region of `doc_path`.

    Resolves the region's kind from the doc's registry (kind+template_version)
    under the active mode (ModeDependentKind dispatch). Enforces invariants:
        - IMMUTABLE  → raises KindViolation
        - APPEND_ONLY → new content must start with the existing content
                        (and the appended portion goes at the end)
        - REPLACEABLE → overwrites the region body
        - GENERATED   → overwrites the region body for its designated machine
                        generator; the editor exposes it as read-only

    Markers must be present; if absent, falls through to the legacy 4-strategy
    chain (Phases 1-3). After Phase 4 cutover (AIDO_HARD_CUTOVER=1), raises
    RegionMarkersAbsent instead.

    Always uses atomic write (.tmp sibling + os.replace) to prevent partial
    writes from corrupting the doc.

    Logs a `write_region` structured event with the chosen strategy, applied
    kind, and bytes changed.
    """
    path = Path(doc_path)
    if not path.exists():
        # F-07 audit fix: surface a RegionMarkersAbsent with the escalating
        # migration message rather than a generic RegionNotFound. The caller
        # (commit_report_node, etc.) needs the migration tier guidance to
        # repair the broken-path situation, not "region not found".
        raise RegionMarkersAbsent(_markers_absent_message(path))
    raw = path.read_text(encoding="utf-8")
    if not raw:
        raise RegionMarkersAbsent(_markers_absent_message(path))

    regions = parse_regions(raw)

    if not regions:
        # Hard block — no legacy fallback. Per D4 hybrid (b+c) and the
        # one-shot implementation strategy: marker-less docs raise from day
        # one, the escalating fix message tells the caller exactly which
        # `aido migrate-*` command to run.
        raise RegionMarkersAbsent(_markers_absent_message(path))

    # Markers present — strict kind enforcement.
    try:
        registry = get_registry_for_doc(raw, doc_kind=doc_kind)
    except DocKindUnknown:
        if doc_kind is None:
            raise
        # Caller passed override but doc lacks frontmatter; rare. Use current version.
        registry = load_registry(doc_kind, CURRENT_VERSION)
    except UnknownTemplateVersion:
        raise

    # Locate the named region in the parsed list.
    target: ParsedRegion | None = next((r for r in regions if r.name == region_name), None)
    if target is None:
        available = sorted(r.name for r in regions)
        raise RegionNotFound(
            f"{path}: region '{region_name}' not found. Regions present: {available}"
        )

    registry_entry = registry.lookup(region_name)
    if registry_entry is None:
        # Region exists in the doc but isn't in the registry — treat the marker's
        # declared kind as authoritative (forward-compat) but log a warning.
        log.warning(
            "write_region_unregistered_region",
            doc_path=str(path),
            region_name=region_name,
            marker_kind=target.kind.value,
            registry_kind=registry.doc_kind,
        )
        effective_kind = target.kind
    else:
        effective_kind = resolve_kind(registry_entry, mode)

    # Enforce kind invariants.
    if effective_kind is RegionKind.IMMUTABLE:
        raise KindViolation(
            f"{path}: region '{region_name}' is IMMUTABLE under mode={mode!r}; no writes permitted."
        )

    lines = raw.splitlines(keepends=True)
    # content lines indices (0-indexed slice): [content_start_line - 1, close_line - 1)
    body_start_idx = target.content_start_line - 1
    body_end_idx = target.close_line - 1
    existing_body = "".join(lines[body_start_idx:body_end_idx])

    new_body = content if content.endswith("\n") else content + "\n"

    if effective_kind is RegionKind.APPEND_ONLY:
        existing_stripped = existing_body.rstrip("\n")
        if not new_body.startswith(existing_stripped):
            raise KindViolation(
                f"{path}: region '{region_name}' is APPEND_ONLY; new content "
                "must start with the existing content (existing content frozen byte-for-byte)."
            )

    # D17: on a REPLACEABLE refine, optionally MERGE (augment) and always
    # run the regression GUARD (unless explicitly bypassed) so a refine cannot
    # silently drop sections / footnote defs.
    if effective_kind is RegionKind.REPLACEABLE and mode == "merge":
        new_body = _merge_region(existing_body, new_body)
        if not new_body.endswith("\n"):
            new_body += "\n"
    # TASK-0: the guard protects REAL prior content from a refine/re-run. The
    # initial commit of a fresh run writes over a stub (only template placeholders),
    # so there is nothing to protect — skip the guard there. "Is this a stub?" is
    # the authoritative frontmatter signal (status: stub / stub: true sentinel), NOT
    # body-text pattern matching. `status` is the robust gate: it flips to "complete"
    # only at the END of commit_report (after the body write), so it stays "stub"
    # across every write of a fresh run, whereas the `stub: true` sentinel can be
    # cleared mid-run by an earlier guarded write (e.g. appendix_provenance).
    _doc_is_stub = _frontmatter_indicates_stub(raw)
    if (
        effective_kind is RegionKind.REPLACEABLE
        and mode in ("refine", "update", "merge")
        and shrink_guard
        and not allow_shrink
        and not _doc_is_stub
    ):
        _check_refine_guard(
            existing_body, new_body, region_name, path, max_shrink_pct=max_shrink_pct
        )

    new_lines = lines[:body_start_idx] + [new_body] + lines[body_end_idx:]
    new_raw = "".join(new_lines)
    bytes_changed = atomic_write(path, new_raw)

    # AD-3: clear the legacy `stub: true` sentinel once real content lands (any
    # non-empty REPLACEABLE write). The authoritative "is this still a stub" signal
    # is the frontmatter `status` (flipped to `complete` by commit_report); this
    # keeps the sentinel consistent without any body-text pattern matching.
    if effective_kind is RegionKind.REPLACEABLE and content.strip():
        try:
            fm = extract_frontmatter(new_raw) or {}
            if fm.get("stub") in (True, "true", "yes", "1"):
                update_frontmatter_field(path, "stub", "false")
        except Exception:  # noqa: BLE001, S110
            pass  # Never block a write over a sentinel-clear failure

    result = WriteResult(
        path=path,
        region_name=region_name,
        strategy="markers",
        kind_applied=effective_kind,
        bytes_changed=bytes_changed,
        warning=None,
    )
    log.info(
        "write_region",
        doc_path=str(path),
        region_name=region_name,
        mode=mode,
        strategy=result.strategy,
        kind_applied=effective_kind.value,
        bytes_changed=bytes_changed,
    )
    return result


def ensure_report_markers_or_raise(doc_path: str | Path) -> None:
    """Pre-flight guard: raise ``RegionMarkersAbsent`` if *doc_path* already
    exists with content but carries no aido region markers.

    Long-running commands that end by writing a report via ``write_region``
    (research, fix, implement) should call this at launch so a marker-less
    target doc fails fast — with the escalating ``aido migrate-*`` guidance —
    instead of crashing in ``commit_report`` after all the work is done.

    A non-existent or empty target is allowed and returns silently: the
    producing flow creates a markered doc from the template at write time.
    Detection uses the same ``parse_regions`` check ``write_region`` applies, so
    the two never diverge.
    """
    path = Path(doc_path)
    if not path.exists():
        return
    raw = path.read_text(encoding="utf-8")
    if raw.strip() and not parse_regions(raw):
        raise RegionMarkersAbsent(_markers_absent_message(path))


def _markers_absent_message(path: Path) -> str:
    """Format the escalating RegionMarkersAbsent message (D4 Phase B)."""
    return (
        f"RegionMarkersAbsent: {path} has no aido region markers.\n\n"
        "This doc predates the structured-doc mutation contract. To fix:\n\n"
        f"  1. Single-doc fix:\n       aido migrate-doc {path}\n\n"
        "  2. Project-wide fix (recommended — sibling docs likely also need it):\n"
        "       aido migrate-docs docs/\n\n"
        "  3. Machine-wide sweep (if this is a previously-untouched host):\n"
        "       aido migrate-all-projects\n\n"
        "Migration is dry-run by default; review the diff, then re-run with --apply.\n"
        "Then re-run your original aido command.\n\n"
        "This is a hard blocker. No --allow-legacy flag exists."
    )


# ---------------------------------------------------------------------------
# update_frontmatter_field — sibling API for YAML field mutations
# ---------------------------------------------------------------------------


def update_frontmatter_field(
    doc_path: str | Path,
    field: str,
    value: str,
    *,
    insert_after: str | None = None,
) -> WriteResult:
    """Update a YAML frontmatter field in-place.

    Idempotent: if the existing value equals `value`, no write (returns "noop").
    If the field is absent and `insert_after` names another field, inserts
    immediately after it; otherwise appends before the closing `---`. If
    `insert_after` names a field that is absent, falls back to append-at-end
    and includes a warning.
    """
    path = Path(doc_path)
    raw = path.read_text(encoding="utf-8") if path.exists() else ""

    if not raw.startswith("---"):
        raise DocKindUnknown(f"{path}: no frontmatter block to update")

    closing = re.search(r"^---\s*$", raw[3:], flags=re.MULTILINE)
    if closing is None:
        raise DocKindUnknown(f"{path}: unclosed frontmatter block")
    fm_end = 3 + closing.end()
    fm_head = raw[:fm_end]
    fm_tail = raw[fm_end:]

    pattern = rf"^{re.escape(field)}:.*$"
    existing_match = re.search(pattern, fm_head, flags=re.MULTILINE)
    warning: str | None = None

    if existing_match:
        existing_line = existing_match.group(0)
        new_line = f"{field}: {value}"
        if existing_line == new_line:
            log.info(
                "write_region",
                doc_path=str(path),
                region_name="<frontmatter>",
                strategy="noop",
                field=field,
                value=value,
                bytes_changed=0,
            )
            return WriteResult(
                path=path,
                region_name="<frontmatter>",
                strategy="noop",
                kind_applied=None,
                bytes_changed=0,
                warning=None,
            )
        updated = re.sub(pattern, new_line, fm_head, count=1, flags=re.MULTILINE) + fm_tail
    else:
        insertion = f"{field}: {value}"
        if insert_after:
            anchor_pattern = rf"^({re.escape(insert_after)}:.*)$"
            anchor_match = re.search(anchor_pattern, fm_head, flags=re.MULTILINE)
            if anchor_match:
                updated = (
                    re.sub(
                        anchor_pattern,
                        r"\1" + "\n" + insertion,
                        fm_head,
                        count=1,
                        flags=re.MULTILINE,
                    )
                    + fm_tail
                )
            else:
                # Anchor missing — append before closing ---.
                updated, warning = (
                    _append_frontmatter_line(raw, insertion),
                    (f"insert_after='{insert_after}' not found; appended at end"),
                )
        else:
            updated = _append_frontmatter_line(raw, insertion)

    bytes_changed = atomic_write(path, updated)
    log.info(
        "write_region",
        doc_path=str(path),
        region_name="<frontmatter>",
        strategy="frontmatter_field_update",
        field=field,
        value=value,
        bytes_changed=bytes_changed,
        warning=warning,
    )
    return WriteResult(
        path=path,
        region_name="<frontmatter>",
        strategy="frontmatter_field_update",
        kind_applied=None,
        bytes_changed=bytes_changed,
        warning=warning,
    )


def _append_frontmatter_line(raw: str, line: str) -> str:
    """Append a line to the frontmatter block (before the closing `---`)."""
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        raise DocKindUnknown("frontmatter block could not be located for append")
    block = match.group(1)
    new_block = block + "\n" + line
    return f"---\n{new_block}\n---\n" + raw[match.end() :]


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------


def has_retired_markers(raw: str) -> bool:
    """True if `raw` contains any retired `aido:region`/`/aido:region` marker."""
    return bool(_RETIRED_REGION_MARKER_RE.search(raw))


def rename_retired_markers(raw: str) -> str:
    """Rename retired `aido:region`/`/aido:region` marker tags to the current
    `doc:region`/`/doc:region` tag name, in place.

    Line-by-line: only lines that match the strict retired-marker grammar are
    rewritten (prefix swap only), so region names, kinds, attrs, content, and
    ordering are otherwise byte-for-byte untouched. Callers should re-parse
    the result with `parse_regions()` to confirm it produced valid markers.
    """
    out: list[str] = []
    for line in raw.splitlines(keepends=True):
        stripped = line.rstrip("\n")
        trailer = line[len(stripped) :]
        if _RETIRED_OPEN_RE.match(stripped) or _RETIRED_CLOSE_RE.match(stripped):
            out.append(stripped.replace("aido:region", "doc:region", 1) + trailer)
        else:
            out.append(line)
    return "".join(out)


def has_markers(doc_path: str | Path) -> bool:
    """Quick check: does the doc have any doc:region marker-like content?

    Returns True if either parse_regions succeeds with at least one region,
    OR the parser raises a structural error (malformed/missing-close/etc.) —
    a doc with broken markers is "marker-bearing but invalid", which the
    validator distinguishes via parse_regions in its own try/except.
    """
    path = Path(doc_path)
    if not path.exists():
        return False
    raw = path.read_text(encoding="utf-8")
    if "<!-- doc:region" not in raw and "<!-- /doc:region" not in raw:
        return False
    try:
        return bool(parse_regions(raw))
    except (
        MalformedMarker,
        MissingClosingMarker,
        MismatchedRegionName,
        NestedRegionError,
    ):
        # The doc has marker-looking content but it's malformed — callers
        # should re-attempt parse_regions to get the specific error.
        return True


def region_names(doc_path: str | Path) -> list[str]:
    """Return the names of all regions in the doc (empty if no markers)."""
    path = Path(doc_path)
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    return [r.name for r in parse_regions(raw)]


def immutable_regions(doc_path: str | Path, *, mode: str | None = None) -> list[str]:
    """Return names of regions whose effective kind is IMMUTABLE under `mode`.

    Reads the doc's registry; falls back to the marker's declared kind for
    regions not in the registry.
    """
    path = Path(doc_path)
    raw = path.read_text(encoding="utf-8")
    parsed = parse_regions(raw)
    if not parsed:
        return []
    try:
        registry = get_registry_for_doc(raw)
    except (DocKindUnknown, UnknownTemplateVersion):
        return [r.name for r in parsed if r.kind is RegionKind.IMMUTABLE]
    out: list[str] = []
    for r in parsed:
        entry = registry.lookup(r.name)
        kind = resolve_kind(entry, mode) if entry is not None else r.kind
        if kind is RegionKind.IMMUTABLE:
            out.append(r.name)
    return out


def mutable_regions(doc_path: str | Path, *, mode: str | None = None) -> list[str]:
    """Return names of regions whose effective kind is NOT IMMUTABLE under `mode`."""
    path = Path(doc_path)
    raw = path.read_text(encoding="utf-8")
    parsed = parse_regions(raw)
    if not parsed:
        return []
    try:
        registry = get_registry_for_doc(raw)
    except (DocKindUnknown, UnknownTemplateVersion):
        return [r.name for r in parsed if r.kind is not RegionKind.IMMUTABLE]
    out: list[str] = []
    for r in parsed:
        entry = registry.lookup(r.name)
        kind = resolve_kind(entry, mode) if entry is not None else r.kind
        if kind is not RegionKind.IMMUTABLE:
            out.append(r.name)
    return out


def is_stub(doc_path: str | Path) -> bool:
    """Return True if the doc is a fresh stub with no real user content.

    TASK-0: authoritative frontmatter signal ONLY — no body-text pattern
    matching. A doc is a stub when its frontmatter says so, via either:
      - `status: stub` — the lifecycle field (set by create_stub, flipped to
        `complete` by commit_report after the body write); the robust gate, and
      - `stub: true` — the legacy sentinel (set by create_stub, cleared on the
        first substantive write_region).
    Both are pattern-free, lifecycle-managed signals. The prior placeholder-prefix
    heuristic fallback was fragile (it never recognized a real structured stub) and
    is removed.
    """
    raw = Path(doc_path).read_text(encoding="utf-8")
    return _frontmatter_indicates_stub(raw)


def switch_region_kind(doc_path: str | Path, region_name: str, new_kind: RegionKind) -> WriteResult:
    """Rewrite a region's marker kind attribute in place.

    Used for the REPLACEABLE → IMMUTABLE transition at write time (e.g.,
    `finalize_draft_node` promoting the research-draft prompt to a locked
    appendix per the N-CV-1 mapping in the design doc).
    """
    path = Path(doc_path)
    raw = path.read_text(encoding="utf-8")
    parsed = parse_regions(raw)
    target = next((r for r in parsed if r.name == region_name), None)
    if target is None:
        available = sorted(r.name for r in parsed)
        raise RegionNotFound(
            f"{path}: region '{region_name}' not found. Regions present: {available}"
        )

    lines = raw.splitlines(keepends=True)
    open_idx = target.open_line - 1
    old_open = lines[open_idx]
    extra_str = "".join(f' {k}="{v}"' for k, v in target.extra_attrs.items())
    new_open = f'<!-- doc:region name="{region_name}" kind="{new_kind.value}"{extra_str} -->' + (
        "\n" if old_open.endswith("\n") else ""
    )
    lines[open_idx] = new_open
    new_raw = "".join(lines)
    bytes_changed = atomic_write(path, new_raw)
    log.info(
        "write_region",
        doc_path=str(path),
        region_name=region_name,
        strategy="kind_switch",
        kind_applied=new_kind.value,
        bytes_changed=bytes_changed,
    )
    return WriteResult(
        path=path,
        region_name=region_name,
        strategy="markers",
        kind_applied=new_kind,
        bytes_changed=bytes_changed,
        warning=None,
    )
