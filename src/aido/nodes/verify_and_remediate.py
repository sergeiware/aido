"""verify_and_remediate_node — D7 auto-fixing integrity verifier.

Sits between round_synthesis_node and commit_report_node in the research graph.
For each REPLACEABLE write:
  1. Compute free metrics (bytes, tag counts, URL counts, section headers,
     identifier references) on pre + post body.
  2. Call the configured model (Sonnet/Opus per D8 depth config; skipped for quick)
     with the verify_and_remediate.md prompt + pre + post + synthesis prompt.
  3. Parse the model's JSON edit operations + fix_log + ambiguous_items.
  4. Apply the edits to post to produce the reconciled body.
  5. Write reconciled body + fix log + ambiguous items to state for
     commit_report_node to consume.
  6. Emit structured telemetry events at every stage.

Skippable via --skip verify_and_remediate_node CLI flag, verify="skip" marker
attribute, or enabled: false in depth config.
"""

from __future__ import annotations

import json
import re
import time
from typing import TYPE_CHECKING

import structlog

from aido.prompts import load_prompt
from aido.research.backends import BackendConfig, make_backend
from aido.research.tier_tags import VERIFIABLE, tier_tag_alternation

if TYPE_CHECKING:
    from aido.state import ResearchState

log = structlog.get_logger("aido.nodes.verify_and_remediate")


# ---------------------------------------------------------------------------
# Free regex metrics (D7 — fed as input so the model doesn't recompute)
# ---------------------------------------------------------------------------


_TAG_RE = re.compile(rf"\[({tier_tag_alternation()})\]")
_URL_RE = re.compile(r"https?://\S+")
_HEADER_RE = re.compile(r"^(#{2,6})\s+(.+?)\s*$", re.MULTILINE)
_IDENT_RE = re.compile(r"\b([DTFRQ]|AD|IC|OQ)-?\d+\b")


def _count_tags(text: str) -> int:
    return len(_TAG_RE.findall(text))


def _count_urls(text: str) -> int:
    return len(_URL_RE.findall(text))


def _section_headers(text: str) -> list[str]:
    return [m.group(2) for m in _HEADER_RE.finditer(text)]


def _identifier_refs(text: str) -> list[str]:
    return sorted({m.group(0) for m in _IDENT_RE.finditer(text)})


def compute_metrics(old: str, new: str) -> dict:
    """Pre/post free metrics — passed to the model as input context."""
    old_bytes = len(old.encode("utf-8"))
    new_bytes = len(new.encode("utf-8"))
    delta = (new_bytes - old_bytes) / max(old_bytes, 1)
    return {
        "old_bytes": old_bytes,
        "new_bytes": new_bytes,
        "delta_pct": f"{delta * 100:+.1f}%",
        "old_tag_count": _count_tags(old),
        "new_tag_count": _count_tags(new),
        "old_url_count": _count_urls(old),
        "new_url_count": _count_urls(new),
        "old_headers": _section_headers(old),
        "new_headers": _section_headers(new),
        "refs_in_new": _identifier_refs(new),
    }


# ---------------------------------------------------------------------------
# JSON edit-op applier
# ---------------------------------------------------------------------------


_FENCED_JSON_RE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)


def parse_verifier_output(raw: str) -> dict:
    """Parse the JSON object from a fenced code block in the model's response.

    Returns a dict with at minimum: edits (list), fix_log (list),
    ambiguous_items (list), summary (str). Missing keys default to empty.

    Raises ValueError if no parseable JSON block found.
    """
    match = _FENCED_JSON_RE.search(raw)
    payload = match.group(1) if match else raw.strip()
    parsed = json.loads(payload)
    return {
        "edits": parsed.get("edits", []) or [],
        "fix_log": parsed.get("fix_log", []) or [],
        "ambiguous_items": parsed.get("ambiguous_items", []) or [],
        "summary": parsed.get("summary", ""),
    }


def _restored_has_body(text: str) -> bool:
    """True if `text` has at least one non-blank, non-heading line (real content).

    TASK-0 no-empty-restore check: a header-only section (or a header-only excerpt)
    has no body and must never be inserted as a "restore".
    """
    for ln in text.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            return True
    return False


def _slice_section_from_prior(prior_body: str, section_name: str) -> str | None:
    """Return the verbatim section (heading + body) named `section_name` from `prior_body`.

    Deterministic source-of-truth restore: matches a `##`/`###` section whose
    heading title equals `section_name` (exact, then substring), and returns it verbatim.
    Returns None when no match is found — never LLM-derived content.
    """
    if not prior_body or not section_name:
        return None
    from aido.doc_contract.region_writer import _split_into_sections

    _, sections = _split_into_sections(prior_body)
    name = section_name.strip().lstrip("#").strip()
    for title, text in sections:  # exact title match first
        if title == name:
            return text
    for title, text in sections:  # substring fallback (truncated/decorated names)
        if name and (name in title or title in name):
            return text
    return None


def apply_edits(post_body: str, edits: list[dict], prior_body: str = "") -> tuple[str, list[str]]:
    """Apply structured edit operations to post_body.

    `prior_body` (the pre-refine body) is the source of truth for `restore_from_prior`: dropped sections are sliced verbatim from it, not regurgitated by the LLM.

    Returns (reconciled_body, list_of_application_errors). Errors are
    captured per-op rather than raised so a single bad op doesn't kill
    the whole reconciliation pass.
    """
    body = post_body
    errors: list[str] = []
    for n, op in enumerate(edits, start=1):
        op_type = op.get("type")
        try:
            if op_type == "replace_in_section":
                old = op["old"]
                new = op["new"]
                if old not in body:
                    errors.append(f"op {n} ({op_type}): 'old' text not found in post body")
                    continue
                body = body.replace(old, new, 1)
            elif op_type == "restore_tag":
                excerpt = op["claim_excerpt"]
                old_tag = op["old_tag"]
                new_tag = op["new_tag"]
                pattern = re.escape(old_tag) + r"\s*" + re.escape(excerpt)
                replacement = f"{new_tag} {excerpt}"
                body, count = re.subn(pattern, replacement, body, count=1)
                if count == 0:
                    errors.append(f"op {n} ({op_type}): claim+tag not found")
            elif op_type == "insert_inline_note":
                anchor = op["after_anchor"]
                note = op["note"]
                if anchor not in body:
                    errors.append(f"op {n} ({op_type}): anchor not found")
                    continue
                body = body.replace(anchor, anchor + " " + note, 1)
            elif op_type == "restore_from_prior":
                # TASK-0: deterministic, lossless restore. Slice the named section out
                # of the ACTUAL prior body (source of truth) and reinsert it verbatim; the
                # LLM-supplied pre_content_excerpt is only a last-resort fallback when the
                # section can't be located in prior. Fail loud (no silent skip / no empty
                # restore) if neither yields real body content.
                anchor = op.get("anchor_text", "")
                pos = op.get("position", "after")
                section_name = op.get("section", "")
                excerpt = op.get("pre_content_excerpt", "")

                sliced = _slice_section_from_prior(prior_body, section_name)
                if sliced is not None and _restored_has_body(sliced):
                    restored = sliced
                elif excerpt.strip():
                    restored = excerpt
                else:
                    errors.append(
                        f"op {n} ({op_type}): cannot restore section '{section_name}' — "
                        "not found in prior body and no usable excerpt (no empty restore)"
                    )
                    continue
                if not _restored_has_body(restored):
                    errors.append(
                        f"op {n} ({op_type}): restore of section '{section_name}' is "
                        "body-less (header only) — rejected (no empty restore)"
                    )
                    continue
                if not anchor or anchor not in body:
                    errors.append(f"op {n} ({op_type}): anchor not found; cannot restore content")
                    continue
                block = restored.strip("\n")
                if pos == "before":
                    body = body.replace(anchor, block + "\n\n" + anchor, 1)
                else:
                    body = body.replace(anchor, anchor + "\n\n" + block, 1)
            elif op_type == "flag_ambiguous":
                # flag_ambiguous itself doesn't mutate the body — the corresponding
                # auto-fix op (which must accompany every flag_ambiguous per the
                # prompt's hard rules) does the body mutation. Tracked only in
                # the ambiguous_items list for the ambiguous_items region.
                continue
            else:
                errors.append(f"op {n}: unknown op type '{op_type}'")
        except (KeyError, TypeError) as e:
            errors.append(f"op {n} ({op_type}): malformed op — missing field {e}")
    return body, errors


def check_body_structure(body: str) -> list[dict]:
    """Deterministically detect duplicate headings, stray H1s, and fragmented footnotes."""
    from aido.doc_contract.region_writer import (
        _FENCE_CLOSE_RE,
        _FENCE_OPEN_RE,
        _SECTION_HEADING_RE,
        _STRAY_H1_RE,
        _heading_match_key,
    )

    if not body:
        return []

    findings: list[dict] = []
    seen_headings: dict[str, int] = {}
    fence: str | None = None
    fence_len = 0
    footnote_blocks = 0
    in_footnote_block = False
    saw_gap_after_footnote = False

    for lineno, raw_line in enumerate(body.splitlines(), start=1):
        if fence is None:
            open_m = _FENCE_OPEN_RE.match(raw_line)
            if open_m:
                fence = open_m.group(1)[0]
                fence_len = len(open_m.group(1))
                if in_footnote_block:
                    in_footnote_block = False
                    saw_gap_after_footnote = True
                continue
        else:
            close_m = _FENCE_CLOSE_RE.match(raw_line)
            if close_m and close_m.group(1)[0] == fence and len(close_m.group(1)) >= fence_len:
                fence = None
                fence_len = 0
            continue

        if _STRAY_H1_RE.match(raw_line):
            findings.append(
                {
                    "class": "stray_h1",
                    "location": f"line {lineno}",
                    "detail": raw_line.strip(),
                }
            )

        heading_m = _SECTION_HEADING_RE.match(raw_line)
        if heading_m:
            title = heading_m.group(2).strip()
            key = _heading_match_key(title)
            if key in seen_headings:
                findings.append(
                    {
                        "class": "duplicate_heading",
                        "location": f"line {lineno}",
                        "detail": f"duplicate heading {title!r} (first seen at line {seen_headings[key]})",
                    }
                )
            else:
                seen_headings[key] = lineno

        if re.match(r"^\[\^([^\]]+)\]:", raw_line):
            if not in_footnote_block:
                if saw_gap_after_footnote:
                    findings.append(
                        {
                            "class": "fragmented_footnotes",
                            "location": f"line {lineno}",
                            "detail": "footnote definitions are split across non-contiguous blocks",
                        }
                    )
                footnote_blocks += 1
                in_footnote_block = True
        elif raw_line.strip():
            if in_footnote_block:
                in_footnote_block = False
                saw_gap_after_footnote = True
            elif footnote_blocks > 0:
                saw_gap_after_footnote = True

    return findings


def remediate_body_structure(body: str) -> tuple[str, list[dict]]:
    """Deterministically strip stray H1s and consolidate fragmented footnote definitions."""
    from aido.doc_contract.region_writer import (
        _extract_top_level_footnote_defs,
        _heading_match_key,
        _sort_footnote_labels,
        _split_into_sections,
        _strip_stray_h1,
    )

    findings = check_body_structure(body)
    if not findings:
        return body, []

    work = body
    fixes: list[dict] = []
    classes = {f["class"] for f in findings}

    if "stray_h1" in classes:
        stripped = _strip_stray_h1(work)
        if stripped != work:
            work = stripped
            fixes.append(
                {
                    "class": "stray_h1",
                    "location": "body",
                    "action": "stripped stray top-level H1 heading(s) from body",
                    "reason": "research body region must not carry top-level H1 headings",
                }
            )

    if "fragmented_footnotes" in classes:
        pre, secs = _split_into_sections(work)
        non_sources = [(k, txt) for k, txt in secs if _heading_match_key(k) != "sources"]
        sources_secs = [txt for k, txt in secs if _heading_match_key(k) == "sources"]
        prose_parts = [p.strip("\n") for p in [pre, *(t for _, t in non_sources)] if p.strip()]
        prose_raw = "\n\n".join(prose_parts)
        prose_clean, prose_defs = _extract_top_level_footnote_defs(prose_raw)
        all_defs = dict(prose_defs)
        sources_extra_parts: list[str] = []
        sources_heading = "## Sources"
        for src_sec in sources_secs:
            lines = src_sec.splitlines()
            if lines:
                sources_heading = lines[0].strip()
            extra, sdefs = _extract_top_level_footnote_defs("\n".join(lines[1:]))
            for lbl, line in sdefs.items():
                all_defs.setdefault(lbl, line)
            if extra.strip():
                sources_extra_parts.append(extra.strip("\n"))
        ordered_defs = [all_defs[lbl] for lbl in _sort_footnote_labels(list(all_defs))]
        out_parts: list[str] = []
        if prose_clean.strip():
            out_parts.append(re.sub(r"\n{3,}", "\n\n", prose_clean).strip("\n"))
        if sources_secs:
            s_lines = [sources_heading]
            if sources_extra_parts:
                s_lines.append("")
                s_lines.append("\n\n".join(sources_extra_parts))
            if ordered_defs:
                s_lines.append("")
                s_lines.extend(ordered_defs)
            out_parts.append("\n".join(s_lines))
        elif ordered_defs:
            out_parts.append("\n".join(ordered_defs))
        work = "\n\n".join(p for p in out_parts if p.strip())
        if work:
            work += "\n"
        fixes.append(
            {
                "class": "fragmented_footnotes",
                "location": "body",
                "action": "consolidated footnote definitions into one contiguous block at end",
                "reason": "research-1.2.0 requires a single contiguous footnote block",
            }
        )

    return work, fixes


def render_ambiguous_block(
    items: list[dict],
    *,
    run_number: int,
    timestamp: str,
    mode: str,
    model: str,
) -> str:
    """Format the ambiguous_items list into the markdown section the doc displays.

    TASK-0 T-03: the render is extended *additively* — when an item carries a
    ``marker`` field (set to ``DEMOTION_GUARD_MARKER`` by ``enforce_demotion_guard``)
    one extra indented line is emitted showing the restored prior→post tags. Items
    without ``marker`` render byte-identically to the pre-change output.
    """
    if not items:
        return ""
    lines = [f"### {timestamp} (Run {run_number}, {mode}, {model})", ""]
    for it in items:
        cls = it.get("class", "?")
        loc = it.get("location") or it.get("section") or "?"
        default = it.get("default_action", "?")
        concern = it.get("concern", "?")
        action = it.get("recommended_action", "?")
        lines.append(f"- **AMBIGUOUS [{cls}]** § {loc}. Default applied: {default}.")
        lines.append(f"  - **Concern:** {concern}")
        lines.append(f"  - **Recommended action:** {action}")
        marker = it.get("marker")
        if marker:
            prior = it.get("prior_tag", "?")
            post = it.get("post_tag", "?")
            lines.append(f"  - **{marker}:** restored {prior} → {post}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Deterministic demotion guard (TASK-0 T-03 — Defects B/C)
# ---------------------------------------------------------------------------

DEMOTION_GUARD_MARKER = "DEMOTION-GUARD"

# downgrade_basis values that ALWAYS justify a downgrade (real evidentiary reason).
_ALLOW_BASES = frozenset({"new_source_cited", "refetch_contradicts"})


def _guard_decision(basis: str, prior_tag: str) -> str:
    """Return ``"restore"`` or ``"allow"`` for a ``tag_downgrade`` (D-3(c), all tiers).

    - ``new_source_cited`` / ``refetch_contradicts`` → allow at any tier.
    - ``epistemic_recalibration`` → allow for lower tiers, but restore ``[VERIFIABLE]``
      (a fetched-URL contract can't be recalibrated away without an in-session re-fetch).
    - ``source_skepticism`` / ``none`` / absent / unknown → restore (bare-skepticism mode).
    """
    if basis in _ALLOW_BASES:
        return "allow"
    if basis == "epistemic_recalibration":
        return "restore" if prior_tag == VERIFIABLE else "allow"
    return "restore"


def _find_ambiguous_entry(items: list[dict], section: str, excerpt: str) -> dict | None:
    """Locate the model-emitted ambiguous_items entry matching a flag op (by location)."""
    for it in items:
        if it.get("class") != "tag_downgrade" or it.get("marker"):
            continue
        loc = it.get("location") or it.get("section") or ""
        if section and loc == section:
            return it
        if excerpt and excerpt in (it.get("claim_excerpt") or ""):
            return it
    return None


def enforce_demotion_guard(
    parsed: dict, prior_body: str, post_body: str
) -> tuple[dict, list[dict]]:
    """Deterministically restore skepticism-/vibes-driven tag downgrades (D-1/D-3(c)).

    Symmetric to ``citation_enforcement_gate``: the verifier LLM flags a
    ``tag_downgrade`` ambiguous and self-reports a ``downgrade_basis``; this layer
    makes the keep-vs-restore decision the LLM got wrong. For each ``flag_ambiguous``
    op of ``class: tag_downgrade`` whose basis does not justify the downgrade, the
    guard: (1) flips its ``default_action`` → ``restored_prior``; (2) synthesizes a
    ``restore_tag`` edit (post_tag → prior_tag) so ``apply_edits`` reverts the body;
    (3) marks/creates the ``ambiguous_items`` entry with the ``DEMOTION_GUARD_MARKER``
    + prior/post tags so the restore surfaces in the doc; (4) appends a ``fix_log``
    entry. Returns ``(parsed, restores)`` where ``restores`` is the per-restore record
    list the node logs as ``verify_demotion_guard_restored`` (one schema, doc + log).

    No-op (returns input unchanged, empty ``restores``) when there are no
    ``tag_downgrade`` flag ops. ``prior_body`` / ``post_body`` are accepted for parity
    with the enforcement-gate signature; the decision is driven by the typed op fields.
    """
    edits = parsed.get("edits") or []
    ambiguous = parsed.get("ambiguous_items") or []
    fix_log = parsed.get("fix_log") or []
    restores: list[dict] = []
    synthesized: list[dict] = []

    for op in edits:
        if op.get("type") != "flag_ambiguous" or op.get("class") != "tag_downgrade":
            continue
        basis = (op.get("downgrade_basis") or "").strip()
        prior_tag = op.get("prior_tag") or ""
        post_tag = op.get("post_tag") or ""
        excerpt = op.get("claim_excerpt") or ""
        section = op.get("section") or ""

        if _guard_decision(basis, prior_tag) == "allow":
            continue
        if op.get("default_action") == "restored_prior":
            continue  # already restored by the model — idempotent, don't double-restore

        op["default_action"] = "restored_prior"

        if excerpt and prior_tag and post_tag:
            synthesized.append(
                {
                    "type": "restore_tag",
                    "section": section,
                    "claim_excerpt": excerpt,
                    "old_tag": post_tag,
                    "new_tag": prior_tag,
                    "class": "tag_downgrade",
                }
            )

        entry = _find_ambiguous_entry(ambiguous, section, excerpt)
        if entry is None:
            entry = {"class": "tag_downgrade", "location": section or excerpt[:80]}
            ambiguous.append(entry)
        entry["default_action"] = "restored_prior"
        entry["marker"] = DEMOTION_GUARD_MARKER
        entry["prior_tag"] = prior_tag
        entry["post_tag"] = post_tag
        entry.setdefault(
            "concern",
            f"downgrade_basis={basis or 'none'} does not justify weakening {prior_tag or 'the tag'}",
        )
        entry.setdefault(
            "recommended_action",
            "Confirm the demotion-guard restore is correct for this claim",
        )

        fix_log.append(
            {
                "class": "tag_downgrade",
                "location": section,
                "action": f"{DEMOTION_GUARD_MARKER}: restored {prior_tag} → {post_tag}",
                "reason": (
                    f"demotion guard: downgrade_basis={basis or 'none'} is insufficient to "
                    f"weaken {prior_tag or 'the prior tag'} (D-3(c))"
                ),
            }
        )
        restores.append(
            {
                "section": section,
                "prior_tag": prior_tag,
                "post_tag": post_tag,
                "claim_excerpt": excerpt[:200],
            }
        )

    edits.extend(synthesized)
    parsed["edits"] = edits
    parsed["ambiguous_items"] = ambiguous
    parsed["fix_log"] = fix_log
    return parsed, restores


# ---------------------------------------------------------------------------
# Depth-config resolution
# ---------------------------------------------------------------------------


def resolve_verify_config(cfg_dict: dict) -> tuple[bool, list[str]]:
    """Extract (enabled, model_list) from a research_config block.

    Returns (enabled, model_list). When the field is absent we apply the
    D12 default (enabled=True, model=["sonnet"]) and emit a startup-time
    WARNING separately via warn_if_verify_block_missing().
    """
    block = (cfg_dict or {}).get("verify_and_remediate") or {}
    enabled = block.get("enabled")
    if enabled is None:
        # D12 default — the warning fires at startup, not here.
        return True, ["sonnet"]
    model = block.get("model")
    if isinstance(model, str):
        model = [model]
    if not model:
        model = ["sonnet"]
    return bool(enabled), list(model)


def warn_if_verify_block_missing(cfg_dict: dict, config_path: str) -> None:
    """Emit `depth_config_missing_verify_field` WARNING when the field is absent (D12)."""
    if (cfg_dict or {}).get("verify_and_remediate") is None:
        log.warning(
            "depth_config_missing_verify_field",
            config_path=config_path,
            applied_default={"enabled": True, "model": ["sonnet"]},
        )


# ---------------------------------------------------------------------------
# The graph node
# ---------------------------------------------------------------------------


def _skip_via_cli_flag(state: dict) -> bool:
    """The CLI passes a `--skip` set via state['skip_nodes']."""
    skip_nodes = state.get("skip_nodes") or []
    return "verify_and_remediate_node" in skip_nodes  # ref: graph_constants.SKIPPABLE_NODES


def _read_prior_body_from_disk(state: dict) -> str:
    """Read the pre-state `body` region content from the on-disk report.

    Used when state['prior_body_for_verify'] isn't pre-populated (tests inject it;
    production graph leaves it to disk). Returns '' if the file doesn't exist
    (first-run case) or doesn't have doc:region markers (legacy doc — verify is
    not meaningful without a structured prior).
    """
    import os as _os
    from pathlib import Path as _Path

    from aido.doc_contract import has_markers, parse_regions

    report_path = state.get("report_path")
    if not report_path or not _os.path.exists(report_path):
        return ""
    path = _Path(report_path)
    if not has_markers(path):
        return ""  # legacy unmarked doc — no structured prior to compare
    raw = path.read_text(encoding="utf-8")
    region_name = state.get("verify_region_name") or "body"
    parsed = parse_regions(raw)
    target = next((r for r in parsed if r.name == region_name), None)
    if target is None:
        return ""
    lines = raw.splitlines(keepends=True)
    return "".join(lines[target.content_start_line - 1 : target.close_line - 1])


def verify_and_remediate_node(state: ResearchState) -> dict:
    """D7 auto-fixing integrity verifier.

    Reads the synthesized body from state['merged_report'], the prior body from
    state['prior_body_for_verify'] (set by commit_report_node's reader, or
    falls back to '' if absent — first-run docs have no prior body), the
    synthesis prompt from state['merge_prompt_used'], runs the configured
    model, applies JSON edits, writes reconciled body + fix log + ambiguous
    items back to state. Skippable per the four mechanisms above.
    """
    if state.get("smoke_mode"):
        log.info("verify_and_remediate_skipped", reason="smoke_mode")
        return {}

    if _skip_via_cli_flag(state):
        log.info("verify_and_remediate_skipped", reason="cli_skip_flag")
        return {}

    cfg_dict = state.get("research_config") or {}
    enabled, model_list = resolve_verify_config(cfg_dict)
    if not enabled:
        log.info(
            "verify_and_remediate_skipped",
            reason="config_disabled",
            thread_id=state.get("thread_id"),
        )
        return {}

    post_body = state.get("merged_report") or state.get("claude_findings") or ""
    if not post_body.strip():
        log.info("verify_and_remediate_skipped", reason="empty_post_body")
        return {}

    prior_body = state.get("prior_body_for_verify")
    if prior_body is None:
        prior_body = _read_prior_body_from_disk(state)
    merge_prompt_used = state.get("merge_prompt_used") or "(synthesis prompt not captured)"
    region_name = state.get("verify_region_name") or "body"
    refine_mode = "refine" if state.get("refine_mode") else "update"

    # First-run docs have no prior body to compare against — no integrity issues
    # are possible (there's no prior state to diverge from). Skip cleanly.
    if not prior_body.strip():
        log.info(
            "verify_and_remediate_skipped",
            reason="no_prior_body_first_run",
            thread_id=state.get("thread_id"),
        )
        return {}

    metrics = compute_metrics(prior_body, post_body)

    model_alias = model_list[0]
    backend_raw = cfg_dict.get("backend", {})
    backend = make_backend(
        BackendConfig(
            **{k: v for k, v in backend_raw.items() if k in BackendConfig.__dataclass_fields__}
        )
    )

    log.info(
        "verify_and_remediate_started",
        thread_id=state.get("thread_id"),
        region_name=region_name,
        mode=refine_mode,
        model=model_alias,
        pre_bytes=metrics["old_bytes"],
        post_bytes=metrics["new_bytes"],
    )

    prompt_text = load_prompt(
        "verify_and_remediate",
        merge_prompt_used=merge_prompt_used,
        old_bytes=metrics["old_bytes"],
        new_bytes=metrics["new_bytes"],
        delta_pct=metrics["delta_pct"],
        old_tag_count=metrics["old_tag_count"],
        new_tag_count=metrics["new_tag_count"],
        old_url_count=metrics["old_url_count"],
        new_url_count=metrics["new_url_count"],
        old_headers=", ".join(metrics["old_headers"]),
        new_headers=", ".join(metrics["new_headers"]),
        refs_in_new=", ".join(metrics["refs_in_new"]),
        old_region_content=prior_body,
        new_region_content=post_body,
    )

    # I-07: Track token usage for cost_usd in the provenance block (F-09 fix).
    # Sonnet pricing ~$3/M in, ~$15/M out; Opus ~$15/M in, ~$75/M out.
    _COST_PER_M_TOKENS = {
        "sonnet": (3.0, 15.0),
        "opus": (15.0, 75.0),
    }

    started = time.time()
    input_tokens = output_tokens = 0
    try:
        response = backend.create(
            model=model_alias,
            messages=[{"role": "user", "content": prompt_text}],
            system="",
            max_tokens=8192,
        )
        raw_text = ""
        for block in getattr(response, "content", []):
            if getattr(block, "type", "") == "text":
                raw_text += block.text
        usage = getattr(response, "usage", None)
        if usage is not None:
            input_tokens = getattr(usage, "input_tokens", 0)
            output_tokens = getattr(usage, "output_tokens", 0)
    except Exception as exc:  # noqa: BLE001
        log.error(
            "verify_and_remediate_error",
            thread_id=state.get("thread_id"),
            error_type=type(exc).__name__,
            error_msg=str(exc),
            phase="llm_call",
            recoverable=True,
        )
        return {}  # Fail soft: synthesis-as-committed stands.

    try:
        parsed = parse_verifier_output(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        log.error(
            "verify_and_remediate_error",
            thread_id=state.get("thread_id"),
            error_type="json_parse_failed",
            error_msg=str(exc),
            phase="json_parse",
            recoverable=True,
        )
        return {}  # Fail soft.

    # TASK-0 T-03: deterministic demotion guard (symmetric to citation_enforcement_gate).
    # Restore skepticism-/vibes-driven tag downgrades the verifier flagged but kept, and
    # surface each restore for monitoring. Runs after parse, before apply_edits.
    parsed, guard_restores = enforce_demotion_guard(parsed, prior_body, post_body)
    for gr in guard_restores:
        log.info(
            "verify_demotion_guard_restored",
            thread_id=state.get("thread_id"),
            section=gr["section"],
            prior_tag=gr["prior_tag"],
            post_tag=gr["post_tag"],
            claim_excerpt=gr["claim_excerpt"],
        )

    edits = parsed["edits"]
    fix_log = parsed["fix_log"]
    ambiguous_items = parsed["ambiguous_items"]
    summary = parsed["summary"]

    if len(edits) > 50:
        log.error(
            "verify_and_remediate_error",
            thread_id=state.get("thread_id"),
            error_type="excessive_fixes",
            error_msg=f"{len(edits)} fixes — exceeds 50; synthesis-as-committed stands.",
            phase="edit_apply",
            recoverable=True,
        )
        return {"verify_fix_log": fix_log, "verify_ambiguous_items": ambiguous_items}

    reconciled, errors = apply_edits(post_body, edits, prior_body=prior_body)
    for err in errors:
        log.error(
            "verify_and_remediate_error",
            thread_id=state.get("thread_id"),
            error_type="edit_apply_failed",
            error_msg=err,
            phase="edit_apply",
            recoverable=True,
        )

    structure_findings = check_body_structure(reconciled)
    if structure_findings:
        for sf in structure_findings:
            log.warning(
                "verify_structure_violation",
                thread_id=state.get("thread_id"),
                region_name=region_name,
                **sf,
            )
        reconciled, structure_fixes = remediate_body_structure(reconciled)
        fix_log = list(fix_log) + structure_fixes

    # Per-finding events for monitoring grep
    for f in fix_log:
        log.info(
            "verify_and_remediate_finding",
            thread_id=state.get("thread_id"),
            region_name=region_name,
            **{k: f.get(k) for k in ("class", "location", "action", "reason")},
        )
    for amb in ambiguous_items:
        log.warning(
            "verify_and_remediate_ambiguous",
            thread_id=state.get("thread_id"),
            region_name=region_name,
            **{
                k: amb.get(k)
                for k in (
                    "class",
                    "location",
                    "default_action",
                    "concern",
                    "recommended_action",
                )
            },
        )

    duration_ms = int((time.time() - started) * 1000)
    class_breakdown: dict[str, int] = {}
    for f in fix_log:
        cls = f.get("class") or "?"
        class_breakdown[cls] = class_breakdown.get(cls, 0) + 1

    if summary.startswith("WARNING:"):
        log.warning(
            "verify_and_remediate_alarm",
            thread_id=state.get("thread_id"),
            summary=summary,
        )

    # Compute cost_usd from token counts (I-07 / F-09 fix).
    in_rate, out_rate = _COST_PER_M_TOKENS.get(model_alias, (3.0, 15.0))
    cost_usd = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000

    log.info(
        "verify_and_remediate_complete",
        thread_id=state.get("thread_id"),
        region_name=region_name,
        fix_count=len(fix_log),
        ambiguous_count=len(ambiguous_items),
        class_breakdown=class_breakdown,
        duration_ms=duration_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost_usd, 4),
        summary=summary,
        model=model_alias,
    )

    return {
        "merged_report": reconciled,
        "claude_findings": reconciled,
        "verify_fix_log": fix_log,
        "verify_ambiguous_items": ambiguous_items,
        "verify_summary": summary,
        "verify_model": model_alias,
        "verify_cost_usd": round(cost_usd, 4),
    }
