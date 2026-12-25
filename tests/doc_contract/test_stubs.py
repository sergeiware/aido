"""Tests for aido.doc_contract.stubs (Phase 2 T-2.1 + T-1.3 structural check)."""

from __future__ import annotations

import json
import subprocess
from importlib import resources
from pathlib import Path

import pytest

from aido.doc_contract import (
    FileExists,
    StubTemplateValidationFailed,
    UnknownDocKind,
    create_stub,
    find_stub_template,
    parse_regions,
    render_stub,
    valid_kinds,
)


def test_valid_kinds_includes_all_fourteen():
    assert set(valid_kinds()) == {
        "research",
        "plan",
        "design",
        "audit",
        "bug",
        "procedure",
        # New Doc Kinds extension:
        "analysis",
        "handoff",
        "tool",
        "test",
        # TASK-0:
        "spec",
        # TASK-0:
        "docket",
        # TASK-0:
        "fable-prompt",
        # TASK-0:
        "goal",
    }


def test_spec_kind_maps_to_specs_dir():
    """TASK-0: valid_kinds() includes 'spec' mapped to the 'specs' directory."""
    from aido.doc_contract.stubs import _KIND_TO_DIR

    assert "spec" in valid_kinds()
    assert _KIND_TO_DIR["spec"] == "specs"


def test_docket_kind_maps_to_docket_dir():
    """TASK-0: valid_kinds() includes 'docket' mapped to the 'docket' directory."""
    from aido.doc_contract.stubs import _KIND_TO_DIR

    assert "docket" in valid_kinds()
    assert _KIND_TO_DIR["docket"] == "docket"


def test_fable_prompt_kind_maps_to_prompts_orchestrator_dir():
    """TASK-0/TASK-0: valid_kinds() includes 'fable-prompt' mapped to the 'prompts/orchestrator'
    directory (ai-harness TASK-0 renamed the canonical STUB's home; the 'fable-prompt' kind token
    itself is unchanged pending a coordinated rename, per TASK-0)."""
    from aido.doc_contract.stubs import _KIND_TO_DIR

    assert "fable-prompt" in valid_kinds()
    assert _KIND_TO_DIR["fable-prompt"] == "prompts/orchestrator"


def test_goal_kind_maps_to_prompts_goal_dir():
    """TASK-0: valid_kinds() includes 'goal' mapped to 'prompts/goal'."""
    from aido.doc_contract.stubs import _KIND_TO_DIR

    assert "goal" in valid_kinds()
    assert _KIND_TO_DIR["goal"] == "prompts/goal"


@pytest.mark.parametrize("kind", ["analysis", "handoff", "tool", "test"])
def test_new_kind_stub_regions_match_registry(kind):
    """Each new kind renders a stub whose regions exactly match its registry."""
    from aido.doc_contract import load_registry

    rendered = render_stub(
        kind,
        vars={"title": f"Demo {kind}", "date": "2026-06-05"},
        repo_root=Path("/nonexistent"),  # force bundled fallback
    )
    region_names = {r.name for r in parse_regions(rendered)}
    registry_names = set(load_registry(kind, "1.0.0").regions.keys())
    assert region_names == registry_names, (kind, region_names ^ registry_names)


def _ai_harness_checkout() -> Path:
    """Locate the sibling canonical source from this checkout's common Git directory."""
    result = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
    )
    git_dir = Path(result.stdout.strip())
    if not git_dir.is_absolute():
        git_dir = (Path(__file__).parent / git_dir).resolve()
    return git_dir.parent.parent / "ai-harness"


def test_find_stub_template_research_bundled():
    """Canonical research STUB.md.jinja must always resolve to a resource object."""
    resource = find_stub_template("research", repo_root=Path("/nonexistent"))
    assert resource.resource.is_file()
    assert resource.name == "research/STUB.md.jinja"


def test_find_stub_template_unknown_kind_raises():
    with pytest.raises(UnknownDocKind):
        find_stub_template("not_a_kind")


def test_render_stub_research_includes_all_v100_regions():
    """Rendered stub for research has exactly the 5 v1.0.0 regions."""
    rendered = render_stub(
        "research",
        vars={"title": "Demo Topic", "date": "2026-05-31"},
        repo_root=Path("/nonexistent"),  # force bundled fallback
    )
    regions = parse_regions(rendered)
    names = {r.name for r in regions}
    assert names == {
        "context",
        "body",
        "ambiguous_items",
        "appendix_research_prompt",
        "appendix_provenance",  # TASK-0 (research-1.1.0)
        "run_history",
    }
    assert 'template_version: "research-1.2.0"' in rendered


def test_render_stub_research_validation_failure_surfaces(monkeypatch, tmp_path):
    """If the rendered stub fails parser validation, render_stub raises."""
    # Inject a broken canonical resource.
    from aido.canonical_resources import ResolvedCanonical

    broken_template = tmp_path / "STUB.md.jinja"
    broken_template.write_text(
        '<!-- doc:region name="x" kind="bogus_kind" -->\nbody\n<!-- /doc:region name="x" -->\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "aido.doc_contract.stubs.find_stub_template",
        lambda *args, **kwargs: ResolvedCanonical(
            broken_template, "package", "research/STUB.md.jinja"
        ),
    )
    with pytest.raises(StubTemplateValidationFailed):
        render_stub("research", vars={"title": "x"}, repo_root=tmp_path)


def test_create_stub_writes_valid_file(tmp_path):
    out = tmp_path / "new-research.md"
    result = create_stub(
        out,
        kind="research",
        title="My Research",
        task="TASK-0",
        repo_root=Path("/nonexistent"),  # use bundled
    )
    assert result == out
    assert out.exists()
    rendered = out.read_text(encoding="utf-8")
    assert 'title: "My Research"' in rendered
    assert "task: TASK-0" in rendered
    regions = parse_regions(rendered)
    assert len(regions) == 6  # TASK-0 added appendix_provenance


def test_create_stub_existing_path_raises_without_force(tmp_path):
    out = tmp_path / "exists.md"
    out.write_text("hi\n", encoding="utf-8")
    with pytest.raises(FileExists):
        create_stub(out, kind="research", title="x", repo_root=Path("/nonexistent"))


def test_create_stub_force_overwrites(tmp_path):
    out = tmp_path / "exists.md"
    out.write_text("preexisting\n", encoding="utf-8")
    create_stub(out, kind="research", title="x", force=True, repo_root=Path("/nonexistent"))
    assert "preexisting" not in out.read_text(encoding="utf-8")
    assert 'template_version: "research-1.2.0"' in out.read_text(encoding="utf-8")


def test_create_stub_missing_parent_dir_raises(tmp_path):
    out = tmp_path / "missing" / "x.md"
    from aido.doc_contract import DocContractError

    with pytest.raises(DocContractError):
        create_stub(out, kind="research", title="x", repo_root=Path("/nonexistent"))


def test_repo_local_stub_does_not_override_canonical(tmp_path):
    """A repo-local Jinja file cannot override resolver-selected canonical content."""
    repo = tmp_path
    repo_stub_dir = repo / "docs" / "research"
    repo_stub_dir.mkdir(parents=True)
    repo_stub = repo_stub_dir / "STUB.md.jinja"
    repo_stub.write_text(
        '---\ntitle: "{{ title }}"\ncategory: research\ntemplate_version: "research-1.0.0"\n---\n'
        '<!-- doc:region name="body" kind="replaceable" -->\nrepo-local content\n'
        '<!-- /doc:region name="body" -->\n',
        encoding="utf-8",
    )
    resolved = find_stub_template("research", repo_root=repo)
    assert resolved.name == "research/STUB.md.jinja"
    rendered = render_stub("research", vars={"title": "x"}, repo_root=repo)
    assert "repo-local content" not in rendered


def test_docket_canonical_stub_round_trips_through_validation(tmp_path):
    """TASK-0: the canonical docket stub renders and parses with registered regions."""
    from aido.doc_contract import load_registry

    output = tmp_path / "demo-docket.md"
    create_stub(output, kind="docket", title="Demo Docket", repo_root=tmp_path)
    region_names = {region.name for region in parse_regions(output.read_text(encoding="utf-8"))}
    registry_names = set(load_registry("docket", "1.0.0").regions)
    assert region_names == registry_names


def test_find_stub_template_invalid_kind_raises_unknown_doc_kind(tmp_path):
    """Post-Phase-3, every kind has a bundled STUB. Only bogus kinds raise."""
    with pytest.raises(UnknownDocKind):
        find_stub_template("notakind", repo_root=tmp_path)


def test_bundled_resources_match_their_locked_ai_harness_blobs():
    """Runtime package fallbacks remain exact copies of the locked canonical source."""
    import importlib.util

    if importlib.util.find_spec("aido._bundled_docs") is None:
        pytest.skip("aido._bundled_docs is not included in the public distribution")
    bundled = resources.files("aido._bundled_docs")
    lock = json.loads(bundled.joinpath("canonical-vendor-lock.json").read_text(encoding="utf-8"))
    checkout = _ai_harness_checkout()
    oid = lock["source"]["resolved_oid"]
    present = subprocess.run(
        ["git", "-C", str(checkout), "cat-file", "-e", f"{oid}^{{commit}}"],
        capture_output=True,
    )
    if present.returncode != 0:
        pytest.skip(f"locked ai-harness commit {oid} is not available in {checkout}")

    for record in lock["resources"]:
        upstream = subprocess.run(
            ["git", "-C", str(checkout), "show", f"{oid}:docs/{record['source_path']}"],
            check=True,
            capture_output=True,
        ).stdout
        assert bundled.joinpath(record["destination_path"]).read_bytes() == upstream
