"""Drift-guard: keep TEMPLATE.md, STUB.md.jinja, and the prompt-appendix format in sync.

The research templates drifted once (the propagated STUB.md.jinja stuck at research-1.1.0
while its TEMPLATE.md + the bundled stub were research-1.2.0; and the prompt TEMPLATE's
"Required Appendix Format" documented a <details> wrapper while every real stub emits a
```text fence). These tests fail loud if those sources of truth diverge again.

The pair being compared lives in **ai-harness**, not project-template. project-template
commit d97912c ("chore: retire copier propagation of doc templates, TASK-0/50") deleted
``template/docs/{research,plans,designs,audits}/{TEMPLATE.md,STUB.md.jinja}`` when the
canonical copies moved to ai-harness. This module kept pointing at the retired location,
where the files are now unconditionally absent, so its "not present" skip fired on every
run and the guard enforced nothing for the whole post-migration window — the
exact failure mode it was written to catch. Absence of a *file inside a present clone* is
therefore a failure here, never a skip; only a machine with no ai-harness clone at all
skips.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from aido.doc_contract import parse_regions, render_stub
from tests._upstream import upstream_ai_harness

AIDO_ROOT = Path(__file__).resolve().parents[2]

# Both in-repo copies of the research stub, each keyed by the path a reader would cite.
#
# ``_bundled_docs`` is the one the RUNTIME actually reads: doc_contract/stubs.py resolves
# canonical-then-``aido._bundled_docs`` with "no repo-local override", and pyproject.toml
# packages only that tree (``src/aido/templates/`` has no ``__init__.py`` and no
# package-data entry). The guard previously watched ONLY ``src/aido/templates/``, so its
# "bundled" side compared canonical against a tree nothing loads — passing by luck because
# all three research copies happen to sit at research-1.2.0. The two trees have already
# diverged elsewhere (audits/STUB.md.jinja is 57 lines under templates/ vs 271 under
# _bundled_docs/), so that luck is not a property to rely on.
#
# Both are checked rather than repointing at one: docs/plans/aido-217-template-stub-drift-
# guard.md D-3 (the decision naming ``src/aido/templates/`` as the sync target) is still
# "pending review", and templates/ is not dead — test_loop_contract_doc_kind.py reads
# tools/loop-contract-TEMPLATE.md, which exists only there. Guarding both keeps either
# copy from drifting while that decision is open; deciding it is TASK-0's job.
BUNDLED_RESEARCH_STUBS = {
    "src/aido/_bundled_docs/research/STUB.md.jinja": (
        AIDO_ROOT / "src/aido/_bundled_docs/research/STUB.md.jinja"
    ),
    "src/aido/templates/research/STUB.md.jinja": (
        AIDO_ROOT / "src/aido/templates/research/STUB.md.jinja"
    ),
}


def _canonical_docs() -> Path:
    """The canonical ``ai-harness/docs`` tree, skipping only when no clone exists.

    ``upstream_ai_harness()`` returns None solely when this machine has no ai-harness
    checkout (it tests for ``.git``), which is the one genuine environment gap. Anything
    missing *below* a resolved clone is a real defect and must reach an assertion.
    """
    upstream = upstream_ai_harness()
    if upstream is None:
        pytest.skip("no ai-harness clone on this machine (canonical doc templates unreachable)")
    return upstream / "docs"


def _require(path: Path, what: str) -> Path:
    """Fail — never skip — when an expected canonical file is missing from a present clone."""
    assert path.is_file(), f"{what} missing from the resolved ai-harness clone: {path}"
    return path


def _resolve_prompt_template() -> Path:
    """Locate the research-prompt TEMPLATE.md, skipping only when no clone exists.

    The canonical copy moved to ai-harness under TASK-0/TASK-0 (aido no longer keeps a
    docs/ copy — the same commit deleted it here). Audited under TASK-0: this resolver
    was *already* finding the canonical correctly, so its test was really running rather
    than silently skipping. It still collapsed "no clone" into "file absent" though, which
    is the TASK-0 shape one layer down, so it now fails on a present-clone-missing-file
    and skips only for a genuinely absent clone.
    """
    return _require(
        _canonical_docs() / "research/prompts/TEMPLATE.md", "research-prompt TEMPLATE.md"
    )


# (kind, ai-harness docs/ subdir)
_KIND_DIRS = [
    ("research", "research"),
    ("plan", "plans"),
    ("design", "designs"),
    ("audit", "audits"),
]


def _template_version(path: Path) -> str | None:
    m = re.search(r'^template_version:\s*"([^"]+)"', path.read_text(encoding="utf-8"), re.MULTILINE)
    return m.group(1) if m else None


def _check_kind_versions_match(docs_root: Path, kind: str, subdir: str) -> None:
    """Assert *kind*'s TEMPLATE.md and STUB.md.jinja under *docs_root* agree on the version.

    Takes the docs root as a parameter so the negative control below can drive the very
    same comparison against a fabricated drifted tree, proving the assertion can go red.
    """
    base = docs_root / subdir
    tmpl = _require(base / "TEMPLATE.md", f"{kind}: TEMPLATE.md")
    stub = _require(base / "STUB.md.jinja", f"{kind}: STUB.md.jinja")
    tv, sv = _template_version(tmpl), _template_version(stub)
    assert tv == sv, (
        f"{kind}: canonical TEMPLATE.md ({tv}) and STUB.md.jinja ({sv}) "
        "template_version drifted — bump them together."
    )


def _check_bundled_matches_canonical(
    docs_root: Path, bundled: Path, label: str = "bundled"
) -> None:
    """Assert *bundled* and *docs_root*'s research stub agree on template_version."""
    canonical = _require(docs_root / "research/STUB.md.jinja", "research: canonical STUB.md.jinja")
    assert _template_version(bundled) == _template_version(canonical), (
        f"{label} research STUB.md.jinja and the canonical ai-harness copy drifted in "
        "template_version"
    )


@pytest.mark.parametrize("kind,subdir", _KIND_DIRS)
def test_canonical_template_and_stub_versions_match(kind, subdir):
    """A kind's canonical TEMPLATE.md and STUB.md.jinja must declare the same template_version."""
    _check_kind_versions_match(_canonical_docs(), kind, subdir)


@pytest.mark.parametrize("relpath", sorted(BUNDLED_RESEARCH_STUBS))
def test_bundled_and_canonical_research_stub_versions_match(relpath):
    """Each in-repo research stub copy and the canonical ai-harness copy must not drift."""
    stub = _require(BUNDLED_RESEARCH_STUBS[relpath], f"in-repo research stub {relpath}")
    _check_bundled_matches_canonical(_canonical_docs(), stub, label=relpath)


def _write_pair(docs_root: Path, subdir: str, template_version: str, stub_version: str) -> None:
    """Materialize a minimal TEMPLATE.md/STUB.md.jinja pair with the given declared versions."""
    base = docs_root / subdir
    base.mkdir(parents=True, exist_ok=True)
    (base / "TEMPLATE.md").write_text(
        f'---\ntemplate_version: "{template_version}"\n---\n', encoding="utf-8"
    )
    (base / "STUB.md.jinja").write_text(
        f'---\ntemplate_version: "{stub_version}"\n---\n', encoding="utf-8"
    )


def test_version_match_guard_fails_on_drift(tmp_path):
    """NEGATIVE CONTROL: the version-match check must go red when the two versions differ.

    Reconstructs the historical fault (a STUB stuck at research-1.1.0 while TEMPLATE.md
    moved to research-1.2.0) and asserts the guard raises. Without this, a guard that
    silently passes everything is indistinguishable from a guard that works — which is
    precisely how TASK-0 went unnoticed.
    """
    _write_pair(tmp_path, "research", "research-1.2.0", "research-1.1.0")
    with pytest.raises(AssertionError, match=r"template_version drifted"):
        _check_kind_versions_match(tmp_path, "research", "research")


def test_version_match_guard_passes_when_versions_agree(tmp_path):
    """Positive control: the same check passes on an identical pair, so the red above is drift."""
    _write_pair(tmp_path, "research", "research-1.2.0", "research-1.2.0")
    _check_kind_versions_match(tmp_path, "research", "research")


def test_version_match_guard_fails_when_a_file_is_missing_from_a_present_clone(tmp_path):
    """NEGATIVE CONTROL: a missing file must FAIL and name the path, not skip (the TASK-0 bug).

    This is the regression that matters: under the old predicate an absent STUB.md.jinja
    produced a skip, so the post-migration deletion read as supported absence for months.

    A bare ``pytest.raises(AssertionError)`` is NOT sufficient here: ``pytest.skip`` raises
    ``Skipped``, which propagates straight out of ``raises`` and reports this test as
    *skipped* rather than failed — so reintroducing the bug would silently mute the very
    control meant to catch it (measured: mutating ``_require`` back to a skip turned this
    into "11 passed, 1 skipped", green). Catch ``Skipped`` explicitly and fail on it.
    """
    _write_pair(tmp_path, "research", "research-1.2.0", "research-1.2.0")
    (tmp_path / "research/STUB.md.jinja").unlink()
    try:
        _check_kind_versions_match(tmp_path, "research", "research")
    except AssertionError as exc:
        assert "STUB.md.jinja missing from the resolved" in str(exc)
    except BaseException as exc:  # noqa: BLE001 — a skip here is the TASK-0 defect itself
        pytest.fail(
            f"a missing canonical file must raise AssertionError, not {type(exc).__name__}: {exc}"
        )
    else:
        pytest.fail("a missing canonical file did not fail the guard at all")


def test_bundled_vs_canonical_guard_fails_on_drift(tmp_path):
    """NEGATIVE CONTROL: the bundled-vs-canonical check must go red when the versions differ."""
    _write_pair(tmp_path, "research", "research-1.2.0", "research-1.1.0")
    bundled = tmp_path / "bundled-STUB.md.jinja"
    bundled.write_text('---\ntemplate_version: "research-1.2.0"\n---\n', encoding="utf-8")
    with pytest.raises(AssertionError, match=r"drifted in template_version"):
        _check_bundled_matches_canonical(tmp_path, bundled)


def test_bundled_vs_canonical_guard_passes_when_versions_agree(tmp_path):
    """Positive control: identical versions pass, so the red above is drift, not a broken probe."""
    _write_pair(tmp_path, "research", "research-1.2.0", "research-1.2.0")
    bundled = tmp_path / "bundled-STUB.md.jinja"
    bundled.write_text('---\ntemplate_version: "research-1.2.0"\n---\n', encoding="utf-8")
    _check_bundled_matches_canonical(tmp_path, bundled)


def test_research_stub_renders_validates_and_uses_text_fence():
    """The rendered research stub parses and its prompt appendix is a ```text fence."""
    rendered = render_stub(
        "research",
        vars={"title": "Drift Guard", "date": "2026-06-10"},
        repo_root=Path("/nonexistent"),  # force bundled fallback
    )
    parse_regions(rendered)  # raises on structural drift
    assert "```text" in rendered
    assert "<summary>Full prompt text</summary>" not in rendered


def test_prompt_template_required_appendix_uses_text_fence():
    """The prompt TEMPLATE 'Required Appendix Format' must match the stub's ```text fence."""
    txt = _resolve_prompt_template().read_text(encoding="utf-8")
    assert "<summary>Full prompt text</summary>" not in txt, (
        "prompt TEMPLATE 'Required Appendix Format' reverted to a <details> wrapper; "
        "stubs emit a ```text fence — keep them consistent."
    )
    idx = txt.index("## Required Appendix Format")
    assert "```text" in txt[idx:], (
        "Required Appendix Format must show the ```text fence the stub appendix emits."
    )
