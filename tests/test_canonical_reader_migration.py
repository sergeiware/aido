"""Focused T-03R regression coverage for canonical-reader hard cutover."""

from __future__ import annotations

import inspect
import json
import subprocess
from pathlib import Path

import pytest

from aido.canonical_resources import CanonicalResourceError, ResolvedCanonical
from aido.doc_contract.stubs import (
    StubTemplateNotFound,
    UnknownDocKind,
    find_stub_template,
    render_stub,
    template_and_stub_markers_match,
)
from aido.graphs_prompt_draft import _read_template
from tests._upstream import has_upstream_commit, upstream_ai_harness

_WORKSPACE = Path(__file__).parents[1]
_BUNDLE_ROOT = _WORKSPACE / "src" / "aido" / "_bundled_docs"


def _bundled(relpath: str) -> Path:
    return _BUNDLE_ROOT / relpath


def _locked_oid() -> str:
    lock = json.loads((_BUNDLE_ROOT / "canonical-vendor-lock.json").read_text(encoding="utf-8"))
    return lock["source"]["resolved_oid"]


def _locked_upstream_blob(relpath: str) -> bytes:
    """Bytes of `docs/<relpath>` at the ai-harness commit this bundle is LOCKED to.

    Deliberately not ai-harness's live working tree. The bundle is a
    byte-bound, review-gated snapshot pinned by canonical-vendor-lock.json to one
    upstream OID, and vendor-manifest.yaml plus test_distribution_review_records
    both attest against that same OID. Comparing against live HEAD instead made
    aido's pre-push gate fail whenever an unrelated ai-harness edit landed (it did,
    on 2026-07-27, blocking two already-committed aido commits), and it could only
    be satisfied by repinning one record away from the locked OID — which breaks
    the very coherence the lock exists to hold. Live-vs-upstream drift is
    canonical-vendor freshness's job (T-04R), where it is correctly advisory.

    Reading a commit rather than the working tree also makes this deterministic:
    it no longer depends on whether a sibling repo happens to have uncommitted edits.
    """
    upstream = upstream_ai_harness()
    if upstream is None:
        pytest.skip("no ai-harness checkout on this machine to read the locked blob from")
    oid = _locked_oid()
    if not has_upstream_commit(upstream, oid):
        pytest.skip(f"ai-harness clone lacks locked commit {oid}")
    show = subprocess.run(
        ["git", "-C", str(upstream), "show", f"{oid}:docs/{relpath}"],
        check=False,
        capture_output=True,
    )
    assert show.returncode == 0, (
        f"{relpath} is absent from locked commit {oid}: "
        f"{show.stderr.decode(errors='replace').strip()}"
    )
    return show.stdout


def _resource(tmp_path: Path, relpath: str, content: str) -> ResolvedCanonical:
    path = tmp_path / Path(relpath).name
    path.write_text(content, encoding="utf-8")
    return ResolvedCanonical(path, "ai-harness", relpath)


def test_find_stub_template_returns_resolved_canonical_and_ignores_repo_local_stub(
    tmp_path, monkeypatch
):
    local = tmp_path / "docs" / "research" / "STUB.md.jinja"
    local.parent.mkdir(parents=True)
    local.write_text("local", encoding="utf-8")
    expected = _resource(tmp_path, "research/STUB.md.jinja", "canonical")
    calls: list[str] = []

    def resolve(relpath, **_kwargs):
        calls.append(relpath)
        return expected

    monkeypatch.setattr("aido.doc_contract.stubs.resolve_canonical", resolve)
    assert find_stub_template("research", repo_root=tmp_path) is expected
    assert calls == ["research/STUB.md.jinja"]


def test_find_stub_template_maps_all_registered_kinds_to_upstream_canonical_paths(
    tmp_path, monkeypatch
):
    expected = _resource(tmp_path, "placeholder", "x")
    seen: list[str] = []
    monkeypatch.setattr(
        "aido.doc_contract.stubs.resolve_canonical",
        lambda relpath, **kwargs: seen.append(relpath) or expected,
    )
    expected_paths = {
        "research": "research/STUB.md.jinja",
        "plan": "plans/STUB.md.jinja",
        "design": "designs/STUB.md.jinja",
        "audit": "audits/STUB.md.jinja",
        "bug": "bugs/STUB.md.jinja",
        "procedure": "procedures/STUB.md.jinja",
        "analysis": "analysis/STUB.md.jinja",
        "handoff": "handoffs/STUB.md.jinja",
        "tool": "tools/STUB.md.jinja",
        "test": "test/STUB.md.jinja",
        "spec": "specs/STUB.md.jinja",
        "docket": "docket/STUB.md.jinja",
        "fable-prompt": "prompts/orchestrator/STUB.md.jinja",
    }
    for kind in expected_paths:
        assert find_stub_template(kind, repo_root=tmp_path) is expected
    assert set(seen) == set(expected_paths.values())


@pytest.mark.parametrize(
    "relpath",
    (
        "analysis/STUB.md.jinja",
        "audits/STUB.md.jinja",
        "bugs/STUB.md.jinja",
        "designs/STUB.md.jinja",
        "docket/STUB.md.jinja",
        "handoffs/STUB.md.jinja",
        "plans/STUB.md.jinja",
        "procedures/STUB.md.jinja",
        "prompts/orchestrator/STUB.md.jinja",
        "research/STUB.md.jinja",
        "specs/STUB.md.jinja",
        "test/STUB.md.jinja",
        "tools/STUB.md.jinja",
    ),
)
def test_vendored_jinja_scaffold_exactly_matches_its_canonical_source(relpath):
    assert _bundled(relpath).read_bytes() == _locked_upstream_blob(relpath)


def test_vendored_ac_practices_exactly_matches_its_reviewed_canonical_source():
    relpath = "procedures/task-authoring-standards.md"
    assert _bundled(relpath).read_bytes() == _locked_upstream_blob(relpath)


def test_find_stub_template_unknown_kind_names_kind():
    with pytest.raises(UnknownDocKind, match="not-a-kind"):
        find_stub_template("not-a-kind")


def test_find_stub_template_resolution_failure_names_resource(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "aido.doc_contract.stubs.resolve_canonical",
        lambda *args, **kwargs: (_ for _ in ()).throw(CanonicalResourceError("unavailable")),
    )
    with pytest.raises(StubTemplateNotFound, match="research/STUB.md.jinja"):
        find_stub_template("research", repo_root=tmp_path)


def test_render_stub_consumes_resolved_content_with_jinja_behaviors(tmp_path, monkeypatch):
    template = (
        "---\ntitle: {{ title }}\ndate: {{ date|default('unknown', true) }}\n---\n"
        '<!-- doc:region name="body" kind="replaceable" -->\n{{ task|default("none", true) }}\n'
        '<!-- /doc:region name="body" -->\n'
    )
    resource = _resource(tmp_path, "research/STUB.md.jinja", template)
    monkeypatch.setattr(
        "aido.doc_contract.stubs.find_stub_template", lambda *args, **kwargs: resource
    )
    rendered = render_stub("research", vars={"title": "Canonical"})
    assert "title: Canonical" in rendered
    assert "date: unknown" in rendered
    assert "none" in rendered


def test_render_stub_preserves_syntax_and_region_failure_diagnostics(tmp_path, monkeypatch):
    bad_jinja = _resource(tmp_path, "research/STUB.md.jinja", "{{ broken")
    monkeypatch.setattr(
        "aido.doc_contract.stubs.find_stub_template", lambda *args, **kwargs: bad_jinja
    )
    with pytest.raises(Exception, match="jinja syntax error"):
        render_stub("research", vars={"title": "x"})

    bad_region = _resource(
        tmp_path,
        "research/STUB.md.jinja",
        '<!-- doc:region name="body" kind="not-a-kind" -->\n<!-- /doc:region name="body" -->',
    )
    monkeypatch.setattr(
        "aido.doc_contract.stubs.find_stub_template", lambda *args, **kwargs: bad_region
    )
    with pytest.raises(Exception, match="parser validation"):
        render_stub("research", vars={"title": "x"})


def test_structural_conformance_reads_resolved_canonical_content(tmp_path):
    template = _resource(
        tmp_path,
        "research/TEMPLATE.md",
        '<!-- doc:region name="body" kind="replaceable" -->\n<!-- /doc:region name="body" -->\n',
    )
    stub = _resource(
        tmp_path,
        "research/STUB.md.jinja",
        '<!-- doc:region name="other" kind="replaceable" -->\n<!-- /doc:region name="other" -->\n',
    )
    ok, message = template_and_stub_markers_match(template, stub)
    assert not ok
    assert "only in TEMPLATE" in message
    assert "only in STUB" in message


def test_prompt_template_reader_uses_resolver_and_propagates_diagnostic(tmp_path, monkeypatch):
    expected = _resource(tmp_path, "research/prompts/TEMPLATE.md", "canonical prompt")
    monkeypatch.setattr(
        "aido.graphs_prompt_draft.resolve_canonical", lambda *args, **kwargs: expected
    )
    assert _read_template() == "canonical prompt"

    monkeypatch.setattr(
        "aido.graphs_prompt_draft.resolve_canonical",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            CanonicalResourceError("template unavailable")
        ),
    )
    with pytest.raises(CanonicalResourceError, match="template unavailable"):
        _read_template()


def test_render_stub_has_no_path_only_template_read():
    source = inspect.getsource(render_stub)
    assert "template_resource.read_text" in source
    assert "template_path" not in source
