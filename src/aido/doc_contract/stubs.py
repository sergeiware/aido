"""Stub rendering — `aido stub create --kind <kind>` (Phase 2 T-2.1).

Known stub kinds resolve from the configured ai-harness canonical source first,
then the exact ``aido._bundled_docs`` package resource. There is no repo-local
override, and a missing canonical resource is a fail-loud diagnostic.

After rendering, the resulting text is validated against the registry —
StubTemplateValidationFailed is raised before any file is written so users
never get a structurally-broken stub on disk.

`aido draft research` uses `create_research_draft_stub()` (not the generic
create_stub) because the draft stub has an extra `prompt_draft` REPLACEABLE
region accumulating user feedback — see T-1.5 + N-CV-1 mapping.
"""

from __future__ import annotations

import os
from pathlib import Path

from jinja2 import Environment, StrictUndefined, TemplateSyntaxError

from aido.canonical_resources import (
    CanonicalResourceError,
    ResolvedCanonical,
    default_package_fallback,
    resolve_canonical,
)

from .exceptions import DocContractError
from .region_writer import atomic_write, parse_regions


class UnknownDocKind(DocContractError):
    """Raised when --kind is not one of {research, plan, design, audit, bug, procedure}."""


class FileExists(DocContractError):
    """Raised when stub target exists and --force was not given."""


class StubTemplateNotFound(DocContractError):
    """Raised when no STUB.md.jinja can be found for the requested kind."""


class StubTemplateValidationFailed(DocContractError):
    """Raised when the rendered stub fails the structural validator."""


# Map CLI --kind value → canonical ai-harness resource directory. Pluralizes
# kinds whose canonical directory differs from the singular CLI spelling.
_KIND_TO_DIR = {
    "research": "research",
    "plan": "plans",
    "design": "designs",
    "audit": "audits",
    "bug": "bugs",
    "procedure": "procedures",
    # New Doc Kinds extension (TASK-0, T-5.2). `analysis` is uncountable and
    # the canonical `test` directory is singular.
    "analysis": "analysis",
    "handoff": "handoffs",
    "tool": "tools",
    "test": "test",
    # TASK-0: spec doc kind. Canonical template lives in ai-harness/docs/specs/
    # (not copier-propagated); repos see it via the TASK-0 symlink mechanism.
    "spec": "specs",
    # TASK-0: docket doc kind. Canonical template lives in ai-harness/docs/docket/.
    "docket": "docket",
    # TASK-0: fable-prompt doc kind. Canonical STUB in ai-harness/docs/prompts/orchestrator/.
    "fable-prompt": "prompts/orchestrator",
    # TASK-0: goal doc kind. Canonical STUB in ai-harness/docs/prompts/goal/.
    "goal": "prompts/goal",
}


def valid_kinds() -> list[str]:
    return sorted(_KIND_TO_DIR.keys())


def find_stub_template(kind: str, *, repo_root: Path | None = None) -> ResolvedCanonical:
    """Locate STUB.md.jinja for the given doc kind.

    Canonical ai-harness content takes precedence over package data. ``repo_root``
    is accepted only for callers transitioning to the hard cutover; it does not
    enable a repo-local override.
    """
    if kind not in _KIND_TO_DIR:
        raise UnknownDocKind(
            f"'{kind}' is not a valid doc kind. Valid kinds: {', '.join(valid_kinds())}."
        )
    subdir = _KIND_TO_DIR[kind]
    relpath = f"{subdir}/STUB.md.jinja"
    start = repo_root or Path(os.environ.get("AIDO_PROJECT_ROOT", os.getcwd()))
    try:
        return resolve_canonical(
            relpath,
            start=start,
            mode="working-tree",
            allow_package_fallback=default_package_fallback(start),
        )
    except CanonicalResourceError as exc:
        raise StubTemplateNotFound(
            f"No canonical STUB.md.jinja for kind '{kind}' at {relpath}: {exc}"
        ) from exc


def render_stub(kind: str, *, vars: dict, repo_root: Path | None = None) -> str:
    """Render a STUB.md.jinja for the given kind with the given vars."""
    template_resource = find_stub_template(kind, repo_root=repo_root)
    src = template_resource.read_text(encoding="utf-8")
    env = Environment(
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        # The defaults filter handles missing optional vars; StrictUndefined
        # makes typos in required vars surface fast.
    )
    try:
        template = env.from_string(src)
    except TemplateSyntaxError as e:
        raise StubTemplateValidationFailed(
            f"STUB.md.jinja for kind '{kind}' has a jinja syntax error: {e.message}"
        ) from e

    # Merge `vars` with default-aware fields so the template never blows up on
    # missing optional values (date, task, jira, etc.).
    safe_vars = {
        "date": None,
        "model": None,
        "registry_id": None,
        "task": None,
        "jira": None,
        "source": None,
        "context": None,
        "prompt": None,
        **vars,
    }
    rendered = template.render(**safe_vars)

    # Validate before any disk write: rendered stub must parse cleanly.
    try:
        parse_regions(rendered)
    except Exception as e:
        raise StubTemplateValidationFailed(
            f"rendered stub for kind '{kind}' failed parser validation: {e}"
        ) from e

    return rendered


def create_stub(
    path: Path,
    *,
    kind: str,
    title: str,
    task: str | None = None,
    jira: str | None = None,
    force: bool = False,
    repo_root: Path | None = None,
    extra_vars: dict | None = None,
) -> Path:
    """Create a new stub at `path`. Raises FileExists if path exists and not --force."""
    if path.exists() and not force:
        raise FileExists(f"'{path}' already exists. Use --force to overwrite.")
    if not path.parent.exists():
        raise DocContractError(f"parent directory does not exist: {path.parent}")

    vars_ = {"title": title}
    if task:
        vars_["task"] = task
    if jira:
        vars_["jira"] = jira
    if extra_vars:
        vars_.update(extra_vars)
    rendered = render_stub(kind, vars=vars_, repo_root=repo_root)

    # Atomic write
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(rendered, encoding="utf-8")
    os.replace(tmp, path)

    # TASK-0 / AD-3: mark the doc as a stub via authoritative frontmatter signals.
    # `status: stub` is the robust gate (held across every write of a fresh run until
    # commit_report flips it to `complete`); `stub: true` is the legacy sentinel.
    # Both let is_stub()/the D17 guard recognize a fresh stub without body-text
    # pattern matching. update_frontmatter_field is idempotent.
    from .region_writer import update_frontmatter_field

    try:
        update_frontmatter_field(path, "status", "stub")
        update_frontmatter_field(path, "stub", "true")
    except Exception:  # noqa: BLE001, S110 — frontmatter write failure is non-fatal; D17 guard uses body-text pattern as fallback
        pass  # Frontmatter may be absent in edge cases

    return path


# ---------------------------------------------------------------------------
# CI structural-marker drift check
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Research draft stub (special — has prompt_draft REPLACEABLE region)
# ---------------------------------------------------------------------------


_RESEARCH_DRAFT_STUB_TEMPLATE = """\
---
title: "{title}"
category: research
tags: [research]
status: draft
source: "{source}"
template_version: "research-1.2.0"
{extra_frontmatter}---

# {title}

**Status:** draft

**Created:** {date}

<!-- doc:region name="context" kind="immutable" -->

## Context

{context}

<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->

(synthesis will populate)

<!-- /doc:region name="body" -->

<!-- doc:region name="ambiguous_items" kind="replaceable" -->

## Ambiguous Items from Auto-Remediation (Post-Run Review)

(none yet — auto-populated by verify_and_remediate node)

<!-- /doc:region name="ambiguous_items" -->

<!-- doc:region name="prompt_draft" kind="replaceable" -->

{seed}

<!-- /doc:region name="prompt_draft" -->

<!-- doc:region name="appendix_research_prompt" kind="replaceable" -->

## Appendix: Research Prompt

**Registry ID:** {registry_id}
**Model:** {model}
**Date:** {date}

[Draft in progress — see prompt_draft region above]

<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="appendix_provenance" kind="replaceable" -->

## Appendix: Provenance Ledger

(none yet — auto-populated at commit from the validated provenance ledger)

<!-- /doc:region name="appendix_provenance" -->

<!-- doc:region name="run_history" kind="append_only" -->

## Run History

<!-- /doc:region name="run_history" -->
"""


def create_research_draft_stub(
    path: Path,
    *,
    seed: str,
    registry_id: str,
    model: str,
    date_str: str,
    title: str | None = None,
    task: str | None = None,
    jira: str | None = None,
    force: bool = False,
) -> Path:
    """Create an `aido draft research` stub with prompt_draft seeded.

    Mirrors the legacy create_stub_with_draft() helper but emits doc:region
    markers instead of the legacy delimiters. The appendix_research_prompt
    region uses kind="replaceable" while drafting (registry's ModeDependentKind
    accepts writes via mode="draft"); finalize_draft_node performs the
    REPLACEABLE → IMMUTABLE transition at write time.
    """
    if path.exists() and not force:
        raise FileExists(f"'{path}' already exists. Use --force to overwrite.")
    if not path.parent.exists():
        raise DocContractError(f"parent directory does not exist: {path.parent}")

    extra = ""
    if task:
        extra += f"task: {task}\n"
    if jira:
        extra += f"jira: {jira}\n"
    extra += f"registry_id: {registry_id}\n"

    rendered = _RESEARCH_DRAFT_STUB_TEMPLATE.format(
        title=title or f"Research Draft ({registry_id})",
        source=f"aido-draft-{date_str}",
        date=date_str,
        registry_id=registry_id,
        model=model,
        seed=seed or "(no seed provided)",
        context="(original framing — set once at stub creation; frozen thereafter.)",
        extra_frontmatter=extra,
    )

    # Validate before write — fail-loud if the template ever drifts
    try:
        parse_regions(rendered)
    except Exception as e:
        raise StubTemplateValidationFailed(
            f"rendered research-draft stub failed parser validation: {e}"
        ) from e

    atomic_write(path, rendered)

    # TASK-0 / AD-3: same authoritative stub signals as create_stub()
    # (status: stub robust gate + stub: true legacy sentinel).
    from .region_writer import update_frontmatter_field

    try:
        update_frontmatter_field(path, "status", "stub")
        update_frontmatter_field(path, "stub", "true")
    except Exception:  # noqa: BLE001, S110 — frontmatter write failure is non-fatal; D17 guard uses body-text pattern as fallback
        pass

    return path


def template_and_stub_markers_match(
    template_path: Path | ResolvedCanonical, stub_path: Path | ResolvedCanonical
) -> tuple[bool, str]:
    """CI check: TEMPLATE.md and rendered STUB.md.jinja must declare the same regions.

    Returns (ok, message). On mismatch the message lists which regions differ.
    """
    template_src = template_path.read_text(encoding="utf-8")
    stub_src = stub_path.read_text(encoding="utf-8")
    rendered_stub = (
        Environment(undefined=StrictUndefined, keep_trailing_newline=True)
        .from_string(stub_src)
        .render(
            title="ci-check",
            date=None,
            model=None,
            registry_id=None,
            task=None,
            jira=None,
            source=None,
            context=None,
            prompt=None,
        )
    )
    template_regions = {(r.name, r.kind) for r in parse_regions(template_src)}
    stub_regions = {(r.name, r.kind) for r in parse_regions(rendered_stub)}
    if template_regions != stub_regions:
        only_in_template = template_regions - stub_regions
        only_in_stub = stub_regions - template_regions
        msg_parts: list[str] = []
        if only_in_template:
            msg_parts.append(f"only in TEMPLATE: {sorted(only_in_template)}")
        if only_in_stub:
            msg_parts.append(f"only in STUB:     {sorted(only_in_stub)}")
        return False, "; ".join(msg_parts)
    return True, "ok"
