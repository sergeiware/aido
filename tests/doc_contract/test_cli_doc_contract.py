"""Tests for TASK-0 Phase 2 CLI commands (T-2.1 + T-2.2 + T-2.3 + T-2.5).

Covers:
- cmd_stub_create: success, --force, error cases (unknown kind, file exists,
  invalid path), valid kinds list
- cmd_validate_doc: clean doc, malformed markers, missing template_version
  warning vs --strict error, unknown template version, file not found, non-md
- cmd_validate_docs: aggregates per-file, --fail-fast, summary line
- cmd_migrate_doc: dry-run output, --apply, already-migrated no-op,
  non-standard layout skip, error cases
- cmd_migrate_docs: aggregates, summary, hook installation
- cmd_migrate_all_projects: blast-radius filter (only copier-linked repos)
- install_pre_commit_hook: writes, chmod +x, idempotent
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess

import pytest

from aido.cli_doc_contract import (
    _build_research_markers,
    _detect_repo_root,
    _validate_one,
    cmd_migrate_all_projects,
    cmd_migrate_doc,
    cmd_migrate_docs,
    cmd_stub_create,
    cmd_validate_doc,
    cmd_validate_docs,
    install_pre_commit_hook,
)
from aido.doc_contract.region_writer import parse_regions

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_args():
    """Default argparse.Namespace for stub create."""

    def _make(**kwargs):
        defaults = {
            "kind": "research",
            "title": "Test",
            "task": None,
            "jira": None,
            "force": False,
            "path": "/tmp/__test_stub.md",
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    return _make


_UNMARKED_RESEARCH_STUB = """\
---
title: "Test"
category: research
status: complete
source: opus-2026-05-30
---

# Test

## Context

Background here.

## Findings

Body content.

## Sources

- Source A

## Appendix: Research Prompt

Prompt text.

## Run History

### Run 1
- aido v1
"""

_MARKERED_RESEARCH = """\
---
title: "Test"
category: research
template_version: "research-1.1.0"
---

# Test

<!-- doc:region name="context" kind="immutable" -->
context content
<!-- /doc:region name="context" -->

<!-- doc:region name="body" kind="replaceable" -->
body content
<!-- /doc:region name="body" -->

<!-- doc:region name="appendix_research_prompt" kind="immutable" -->
prompt
<!-- /doc:region name="appendix_research_prompt" -->

<!-- doc:region name="appendix_provenance" kind="replaceable" -->
(none yet)
<!-- /doc:region name="appendix_provenance" -->

<!-- doc:region name="run_history" kind="append_only" -->
## Run History
<!-- /doc:region name="run_history" -->
"""

# Pre-TASK-0/TASK-0 tag name — a doc with real content on the RETIRED
# `aido:region` marker, not the current `doc:region` one (TASK-0/TASK-0).
_RETIRED_TAGGED_AUDIT = """\
---
category: audit
template_version: "audit-1.0.0"
---

<!-- aido:region name="scope" kind="replaceable" -->

Scope content here.

<!-- /aido:region name="scope" -->

<!-- aido:region name="round_1_findings" kind="replaceable" -->

Finding one.

<!-- /aido:region name="round_1_findings" -->
"""


# ---------------------------------------------------------------------------
# T-2.1 — aido stub create
# ---------------------------------------------------------------------------


class TestCmdStubCreate:
    def test_creates_research_stub(self, tmp_path, stub_args):
        out = tmp_path / "x.md"
        rc = cmd_stub_create(stub_args(path=str(out)))
        assert rc == 0
        assert out.exists()
        content = out.read_text(encoding="utf-8")
        assert 'template_version: "research-1.2.0"' in content
        assert parse_regions(content), "expected at least one well-formed region marker"

    def test_unknown_kind_error(self, tmp_path, stub_args, capsys):
        # argparse validates --kind via choices; bypass that to test the inner handler
        rc = cmd_stub_create(stub_args(kind="bogus", path=str(tmp_path / "x.md")))
        assert rc == 1
        err = capsys.readouterr().err
        assert "ERROR" in err
        assert "not a valid doc kind" in err.lower() or "unknown" in err.lower()

    def test_file_exists_without_force_errors(self, tmp_path, stub_args):
        out = tmp_path / "exists.md"
        out.write_text("hi\n", encoding="utf-8")
        rc = cmd_stub_create(stub_args(path=str(out)))
        assert rc == 1
        assert out.read_text(encoding="utf-8") == "hi\n"

    def test_file_exists_with_force_overwrites(self, tmp_path, stub_args):
        out = tmp_path / "exists.md"
        out.write_text("hi\n", encoding="utf-8")
        rc = cmd_stub_create(stub_args(path=str(out), force=True))
        assert rc == 0
        assert parse_regions(out.read_text(encoding="utf-8")), (
            "expected at least one well-formed region marker"
        )

    def test_creates_markerless_goal_stub_that_validates(self, tmp_path, stub_args):
        import importlib.util

        try:
            has_goal = (
                importlib.util.find_spec("aido.doc_contract.registries.goal._1_0_0") is not None
            )
        except ModuleNotFoundError:
            has_goal = False
        if not has_goal:
            pytest.skip("goal doc kind is not included in the public distribution")
        out = tmp_path / "goal.md"
        assert cmd_stub_create(stub_args(kind="goal", path=str(out))) == 0
        assert parse_regions(out.read_text(encoding="utf-8")) == []
        assert not [finding for finding in _validate_one(out) if finding.severity == "ERROR"]


# ---------------------------------------------------------------------------
# T-2.3 — aido validate-doc / validate-docs
# ---------------------------------------------------------------------------


class TestValidateDoc:
    def test_valid_markered_doc(self, tmp_path):
        p = tmp_path / "ok.md"
        p.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        findings = _validate_one(p)
        errors = [f for f in findings if f.severity == "ERROR"]
        assert errors == [], f"unexpected errors: {findings}"

    def test_accepts_generated_audit_loop_receipt_region(self, tmp_path):
        """Audit-loop receipts remain validator-valid without becoming replaceable."""
        p = tmp_path / "audit.md"
        p.write_text(
            '---\ncategory: audit\ntemplate_version: "audit-1.0.0"\n---\n'
            '<!-- doc:region name="loop_receipt" kind="generated" -->\n'
            "[Machine-authored loop receipt.]\n"
            '<!-- /doc:region name="loop_receipt" -->\n',
            encoding="utf-8",
        )

        findings = _validate_one(p)

        errors = [f for f in findings if f.severity == "ERROR"]
        assert errors == [], f"unexpected errors: {findings}"

    def test_missing_file_error(self, tmp_path):
        findings = _validate_one(tmp_path / "nonexistent.md")
        assert any(f.severity == "ERROR" and "not found" in f.message for f in findings)

    def test_non_md_file_error(self, tmp_path):
        p = tmp_path / "x.txt"
        p.write_text("hi", encoding="utf-8")
        findings = _validate_one(p)
        assert any(f.severity == "ERROR" and "not a .md" in f.message for f in findings)

    def test_marker_less_doc_error(self, tmp_path):
        p = tmp_path / "unmarked.md"
        p.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        findings = _validate_one(p)
        assert any(f.severity == "ERROR" and "aido migrate-doc" in f.message for f in findings)

    def test_malformed_marker_error(self, tmp_path):
        p = tmp_path / "bad.md"
        # Single broken marker (missing close)
        p.write_text(
            "---\ncategory: research\ntemplate_version: research-1.0.0\n---\n"
            '<!-- doc:region name="body" kind="replaceable" -->\nbody\n',
            encoding="utf-8",
        )
        findings = _validate_one(p)
        assert any(f.severity == "ERROR" for f in findings)

    def test_missing_template_version_warning(self, tmp_path):
        p = tmp_path / "noversion.md"
        p.write_text(
            "---\ncategory: research\n---\n"
            '<!-- doc:region name="body" kind="replaceable" -->\nbody\n'
            '<!-- /doc:region name="body" -->\n',
            encoding="utf-8",
        )
        findings = _validate_one(p)
        assert any(f.severity == "WARNING" and "Template" in f.message for f in findings)

    def test_missing_template_version_strict_error(self, tmp_path):
        p = tmp_path / "noversion.md"
        p.write_text(
            "---\ncategory: research\n---\n"
            '<!-- doc:region name="body" kind="replaceable" -->\nbody\n'
            '<!-- /doc:region name="body" -->\n',
            encoding="utf-8",
        )
        findings = _validate_one(p, strict=True)
        assert any(f.severity == "ERROR" and "Template" in f.message for f in findings)

    def test_unknown_template_version_error(self, tmp_path):
        p = tmp_path / "future.md"
        p.write_text(
            '---\ncategory: research\ntemplate_version: "research-99.0.0"\n---\n'
            '<!-- doc:region name="body" kind="replaceable" -->\nbody\n'
            '<!-- /doc:region name="body" -->\n',
            encoding="utf-8",
        )
        findings = _validate_one(p)
        assert any(
            f.severity == "ERROR" and "UnknownTemplateVersion" in f.message for f in findings
        )

    def test_cmd_validate_doc_returns_zero_on_clean(self, tmp_path):
        p = tmp_path / "ok.md"
        p.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        rc = cmd_validate_doc(argparse.Namespace(path=str(p), strict=False))
        assert rc == 0

    def test_cmd_validate_doc_returns_one_on_error(self, tmp_path):
        p = tmp_path / "unmarked.md"
        p.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        rc = cmd_validate_doc(argparse.Namespace(path=str(p), strict=False))
        assert rc == 1


class TestValidateDocs:
    def test_aggregates_per_file(self, tmp_path, capsys):
        good = tmp_path / "good.md"
        good.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        bad = tmp_path / "bad.md"
        bad.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        rc = cmd_validate_docs(argparse.Namespace(dir=str(tmp_path), strict=False, fail_fast=False))
        out = capsys.readouterr()
        combined = out.out + out.err
        assert "1 OK" in combined
        assert "1 FAIL" in combined
        assert rc == 1

    def test_fail_fast_halts_on_first_error(self, tmp_path):
        bad1 = tmp_path / "1bad.md"
        bad2 = tmp_path / "2bad.md"
        bad1.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        bad2.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        # With fail_fast we still get rc=1; the second file is unprocessed
        rc = cmd_validate_docs(argparse.Namespace(dir=str(tmp_path), strict=False, fail_fast=True))
        assert rc == 1


# ---------------------------------------------------------------------------
# T-2.2 — aido migrate-doc / migrate-docs / migrate-all-projects
# ---------------------------------------------------------------------------


class TestMigrateDoc:
    def test_migrates_standard_research_layout_dry_run(self, tmp_path, capsys):
        p = tmp_path / "doc.md"
        p.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=False, dry_run=True))
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        # File not modified: no region marker written
        assert parse_regions(p.read_text(encoding="utf-8")) == []

    def test_apply_writes_markers(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        text = p.read_text(encoding="utf-8")
        assert parse_regions(text), "expected at least one well-formed region marker"
        assert 'template_version: "research-1.1.0"' in text

    def test_idempotent_on_already_migrated(self, tmp_path, capsys):
        p = tmp_path / "doc.md"
        p.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        out = capsys.readouterr().out
        assert "SKIP" in out
        assert "already" in out.lower()

    def test_renames_retired_tags_in_place_dry_run(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text(_RETIRED_TAGGED_AUDIT, encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=False, dry_run=True))
        assert rc == 0
        # File untouched (dry run) — old tags still there
        assert "aido:region" in p.read_text(encoding="utf-8")

    def test_renames_retired_tags_in_place_apply(self, tmp_path):
        p = tmp_path / "doc.md"
        p.write_text(_RETIRED_TAGGED_AUDIT, encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        text = p.read_text(encoding="utf-8")

        # No old-style tags survive
        assert "aido:region" not in text
        # Exactly the SAME region names/count as the input — no new regions invented
        assert [r.name for r in parse_regions(text)] == ["scope", "round_1_findings"]
        # No orphaned close tags, no duplicate names, no unbalanced markers
        assert text.count('<!-- doc:region name="scope"') == 1
        assert text.count('<!-- /doc:region name="scope"') == 1
        # Original content preserved verbatim, not replaced with a placeholder stub
        assert "Scope content here." in text
        assert "Finding one." in text
        assert "(empty — populated as work progresses)" not in text

    def test_lenient_migration_synthesises_missing_appendix(self, tmp_path, capsys):
        """Per TASK-0 migration policy: docs with no Appendix synthesize one."""
        p = tmp_path / "weird.md"
        p.write_text(
            "---\ncategory: research\n---\n\n# Weird\n\nNo appendix in original.\n",
            encoding="utf-8",
        )
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        text = p.read_text(encoding="utf-8")
        # Synthesized appendix placeholder
        assert "Original prompt not recorded" in text
        # All 5 regions present
        assert '<!-- doc:region name="context"' in text
        assert '<!-- doc:region name="appendix_research_prompt"' in text

    def test_missing_file_error(self, tmp_path):
        rc = cmd_migrate_doc(
            argparse.Namespace(path=str(tmp_path / "nope.md"), apply=False, dry_run=True)
        )
        assert rc == 1

    def test_plan_kind_migrates_with_generic_markers(self, tmp_path, capsys):
        """Phase 3: non-research kinds get the generic-marker treatment."""
        p = tmp_path / "plan.md"
        p.write_text("---\ncategory: plan\n---\n\n## Overview\n\nplan body\n", encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        text = p.read_text(encoding="utf-8")
        assert '<!-- doc:region name="overview"' in text
        assert '<!-- doc:region name="decisions"' in text
        assert '<!-- doc:region name="approval_log" kind="append_only" -->' in text
        assert 'template_version: "plan-1.0.0"' in text

    def test_analysis_kind_migrates_with_canonical_registry_regions(self, tmp_path):
        p = tmp_path / "analysis.md"
        p.write_text(
            "---\ncategory: analysis\n---\n\n# Analysis\n\nExisting analysis body.\n",
            encoding="utf-8",
        )

        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))

        assert rc == 0
        text = p.read_text(encoding="utf-8")
        assert '<!-- doc:region name="overview" kind="replaceable" -->' in text
        assert '<!-- doc:region name="context" kind="replaceable" -->' in text
        assert '<!-- doc:region name="options" kind="replaceable" -->' in text
        assert '<!-- doc:region name="recommendation" kind="replaceable" -->' in text
        assert '<!-- doc:region name="revision_log" kind="append_only" -->' in text
        assert 'template_version: "analysis-1.0.0"' in text

    def test_unknown_kind_skipped(self, tmp_path, capsys):
        p = tmp_path / "weird.md"
        p.write_text("---\ncategory: notarealkind\n---\n\n# Weird\n", encoding="utf-8")
        rc = cmd_migrate_doc(argparse.Namespace(path=str(p), apply=True, dry_run=False))
        assert rc == 0
        out = capsys.readouterr().out
        assert "not in registry" in out


class TestMigrateDocs:
    def test_aggregates_directory_results(self, tmp_path, capsys):
        # Pre-init a fake .git so install_pre_commit_hook doesn't fail mid-run
        (tmp_path / ".git").mkdir()
        ok = tmp_path / "ok.md"
        ok.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        already = tmp_path / "already.md"
        already.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        rc = cmd_migrate_docs(
            argparse.Namespace(dir=str(tmp_path), apply=True, dry_run=False, fail_fast=False)
        )
        out = capsys.readouterr().out
        assert "Migration summary" in out
        assert "1 migrated" in out
        assert "1 already migrated" in out
        assert rc == 0

    def test_installs_pre_commit_hook_when_migrating(self, tmp_path, capsys):
        # Real git repo -- _detect_repo_root now validates via `git rev-parse`,
        # so a bare `.git` directory no longer counts.
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        ok = tmp_path / "doc.md"
        ok.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")
        cmd_migrate_docs(
            argparse.Namespace(dir=str(tmp_path), apply=True, dry_run=False, fail_fast=False)
        )
        hook = tmp_path / ".githooks" / "pre-commit"
        assert hook.exists()
        if os.name != "nt":  # POSIX exec bits aren't meaningful on Windows
            assert hook.stat().st_mode & 0o111  # executable

    def test_missing_dir_error(self, tmp_path):
        rc = cmd_migrate_docs(
            argparse.Namespace(
                dir=str(tmp_path / "nope"), apply=False, dry_run=True, fail_fast=False
            )
        )
        assert rc == 1


class TestMigrateAllProjects:
    def test_blast_radius_filter_skips_non_copier_repos(self, tmp_path, capsys):
        # Two projects: one with copier.yml (target), one without (skip)
        target = tmp_path / "good-project"
        (target / "docs").mkdir(parents=True)
        (target / "copier.yml").write_text("_min_copier_version: 9.0.0\n", encoding="utf-8")
        ok_doc = target / "docs" / "x.md"
        ok_doc.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")

        ignored = tmp_path / "third-party"
        (ignored / "docs").mkdir(parents=True)
        ignored_doc = ignored / "docs" / "y.md"
        ignored_doc.write_text(_UNMARKED_RESEARCH_STUB, encoding="utf-8")

        rc = cmd_migrate_all_projects(
            argparse.Namespace(apply=False, dry_run=True, base_dir=str(tmp_path))
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "third-party" in out
        assert "not copier-linked" in out
        assert "good-project" in out


class TestInstallPreCommitHook:
    def test_writes_hook_with_correct_contents(self, tmp_path):
        installed, _msg = install_pre_commit_hook(tmp_path)
        assert installed is True
        hook = tmp_path / ".githooks" / "pre-commit"
        assert hook.exists()
        content = hook.read_text(encoding="utf-8")
        assert "aido validate-doc" in content
        assert "SKIP_AIDO_VALIDATE" in content
        if os.name != "nt":  # POSIX exec bits aren't meaningful on Windows
            assert hook.stat().st_mode & 0o111

    def test_idempotent_when_already_installed(self, tmp_path):
        install_pre_commit_hook(tmp_path)
        installed2, msg = install_pre_commit_hook(tmp_path)
        assert installed2 is False
        assert "already" in msg.lower()

    def test_handles_existing_unrelated_hook(self, tmp_path):
        """If a different pre-commit hook already exists, do not overwrite."""
        hook_dir = tmp_path / ".githooks"
        hook_dir.mkdir()
        hook = hook_dir / "pre-commit"
        original = "#!/bin/bash\necho 'some other hook'\n"
        hook.write_text(original, encoding="utf-8")
        installed, msg = install_pre_commit_hook(tmp_path)
        assert installed is False
        assert "not overwritten" in msg.lower()
        assert hook.read_text(encoding="utf-8") == original


class TestBuildResearchMarkers:
    def test_wraps_standard_layout(self):
        new_raw, msg = _build_research_markers(_UNMARKED_RESEARCH_STUB)
        assert msg == "ok"
        assert '<!-- doc:region name="context" kind="immutable" -->' in new_raw
        assert '<!-- doc:region name="body" kind="replaceable" -->' in new_raw
        assert '<!-- doc:region name="appendix_research_prompt" kind="immutable" -->' in new_raw
        assert '<!-- doc:region name="run_history" kind="append_only" -->' in new_raw
        assert 'template_version: "research-1.1.0"' in new_raw

    def test_rejects_non_research(self):
        new_raw, msg = _build_research_markers("---\ncategory: plan\n---\n# Plan\n")
        assert not new_raw
        assert "not category: research" in msg

    def test_lenient_with_missing_appendix(self):
        """No appendix in source → synthesize a placeholder appendix region."""
        doc = "---\ncategory: research\n---\n\n## Context\n\nx\n\n## Findings\n\ny\n"
        new_raw, msg = _build_research_markers(doc)
        assert new_raw
        assert msg == "ok"
        assert "Original prompt not recorded" in new_raw

    def test_lenient_with_missing_context(self):
        """No context in source → synthesize a placeholder context region."""
        doc = (
            "---\ncategory: research\n---\n\n## Findings\n\ny\n\n"
            "## Appendix: Research Prompt\n\nprompt\n"
        )
        new_raw, msg = _build_research_markers(doc)
        assert new_raw
        assert msg == "ok"
        assert "context not recorded" in new_raw

    def test_migrate_research_and_generic_docs_emit_no_double_blank_lines(self):
        from aido.cli_doc_contract import _build_generic_kind_markers

        research = (
            "---\ntitle: T\ncategory: research\n---\n\n# Heading\n\n## Findings\n\nBody text.\n"
        )
        new_research, msg = _build_research_markers(research)
        assert msg == "ok"
        assert "\n\n\n" not in new_research

        plan = "---\ntitle: P\ncategory: plan\n---\n\n# Plan\n\nBody.\n"
        new_plan, msg2 = _build_generic_kind_markers(plan, "plan")
        assert msg2 == "ok"
        assert "\n\n\n" not in new_plan


class TestDetectRepoRoot:
    def test_finds_git_root(self, tmp_path):
        subprocess.run(["git", "init", str(tmp_path)], check=True, capture_output=True)
        sub = tmp_path / "docs" / "research"
        sub.mkdir(parents=True)
        assert _detect_repo_root(sub) == tmp_path

    def test_ignores_incomplete_git_marker(self, tmp_path):
        (tmp_path / ".git").mkdir()
        assert _detect_repo_root(tmp_path) is None

    def test_returns_none_when_no_git(self, tmp_path):
        assert _detect_repo_root(tmp_path) is None


# ---------------------------------------------------------------------------
# Fence-aware section detection regression tests
# ---------------------------------------------------------------------------

# A research stub whose Appendix fenced block contains heading-like lines.
# There is NO real Context/Background section outside the fence.
_STUB_WITH_FENCED_HEADINGS = """\
---
title: "Fence Test"
category: research
status: stub
source: opus-2026-06-01
---

# Fence Test

## Appendix: Research Prompt

```text
You are a research assistant.

## Background

Provide thorough analysis.

## Research questions

1. What is X?
2. What is Y?

## Output requirements

- Bullet A
- Bullet B
```

"""

# The regex used by _extract_stub_prompt in cli.py to pull the prompt from
# the appendix region.  We verify it still extracts the full fenced content.
_EXTRACT_PROMPT_RE = re.compile(
    r"##\s+Appendix:\s+Research Prompt.*?```(?:\w*\n)?(.*?)```",
    re.DOTALL | re.IGNORECASE,
)


class TestFenceAwareSectionDetection:
    def test_regression_fenced_headings_do_not_mis_segment(self):
        """Headings inside a fenced prompt must not be treated as doc sections.

        After migration there must be exactly one ## Appendix: Research Prompt
        heading in the output, no orphaned/unclosed fences before region
        markers, and the fenced prompt (including its inner headings) must end
        up intact inside the appendix_research_prompt region.
        """
        new_raw, msg = _build_research_markers(_STUB_WITH_FENCED_HEADINGS)
        assert msg == "ok", f"migration failed: {msg}"

        # Exactly one Appendix heading
        appendix_count = new_raw.count("## Appendix: Research Prompt")
        assert appendix_count == 1, (
            f"Expected 1 '## Appendix: Research Prompt', found {appendix_count}.\n\n{new_raw}"
        )

        # The appendix region must contain a complete, balanced fenced block.
        # parse_regions raises on mis-placed markers; additionally we assert no
        # region marker is stranded inside an open fence in the output.
        parse_regions(new_raw)  # raises if any marker is inside an unclosed fence

        # The appendix_research_prompt region contains the full fenced prompt
        ap_region_re = re.compile(
            r'<!-- doc:region name="appendix_research_prompt".*?-->(.*?)'
            r'<!-- /doc:region name="appendix_research_prompt"',
            re.DOTALL,
        )
        region_m = ap_region_re.search(new_raw)
        assert region_m, "appendix_research_prompt region not found in output"
        region_content = region_m.group(1)
        assert "## Background" in region_content, "Inner heading lost from appendix region"
        assert "## Research questions" in region_content
        assert "## Output requirements" in region_content

        # _extract_stub_prompt pattern still captures the full prompt
        extract_m = _EXTRACT_PROMPT_RE.search(new_raw)
        assert extract_m, "_extract_stub_prompt regex found no match"
        extracted = extract_m.group(1)
        assert "## Background" in extracted
        assert "## Research questions" in extracted
        assert "## Output requirements" in extracted

    def test_regression_fails_without_fence_guard(self):
        """Verify the old buggy _find would mis-detect Background inside the fence.

        We simulate the old behaviour by running a bare re.search (no fence
        awareness) against the body and confirm it wrongly finds ## Background
        inside the fence — proving the guard is necessary.
        """
        import re as _re

        lines = _STUB_WITH_FENCED_HEADINGS.splitlines(keepends=True)
        fm_end = next(i + 1 for i, ln in enumerate(lines) if i > 0 and ln.strip() == "---")
        body = "".join(lines[fm_end:])

        # Naive (buggy) search finds ## Background inside the fence
        naive_m = _re.search(r"^## Background", body, _re.MULTILINE)
        assert naive_m is not None, (
            "Expected naive search to find ## Background inside fence — test setup is wrong"
        )

        # Fence-aware _find must NOT find it (no real section outside fence)
        from aido.cli_doc_contract import _build_research_markers as _brm

        new_raw, _msg = _brm(_STUB_WITH_FENCED_HEADINGS)
        # If fence-guard were absent, context region would contain garbage
        # from inside the fence (the "context not recorded" placeholder would
        # NOT appear because _find("## Background") would have returned >= 0).
        assert "context not recorded" in new_raw, (
            "Fence guard appears inactive: context placeholder missing, "
            "suggesting ## Background inside fence was used as context_start"
        )

    def test_no_false_negative_real_context_outside_fence(self):
        """A real ## Context section outside any fence is still detected and wrapped."""
        doc = """\
---
title: "Real Context"
category: research
status: complete
---

## Context

This is the real context section.

## Findings

Body content here.

## Appendix: Research Prompt

```text
## Background

Some fenced heading that must not interfere.
```

## Run History

### Run 1
- done
"""
        new_raw, msg = _build_research_markers(doc)
        assert msg == "ok"

        # The real context section is inside the context region
        ctx_region_re = re.compile(
            r'<!-- doc:region name="context".*?-->(.*?)<!-- /doc:region name="context"',
            re.DOTALL,
        )
        ctx_m = ctx_region_re.search(new_raw)
        assert ctx_m, "context region not found"
        assert "real context section" in ctx_m.group(1), (
            "Real context content missing from context region"
        )


# ---------------------------------------------------------------------------
# AD-5 (b): ambiguous_items preservation check
# ---------------------------------------------------------------------------


class TestCheckAmbiguousItemsPreservation:
    from aido.cli_doc_contract import check_ambiguous_items_preservation

    def _call(self, prior, current, tmp_path):
        from aido.cli_doc_contract import check_ambiguous_items_preservation

        return check_ambiguous_items_preservation(prior, current, tmp_path / "doc.md")

    def test_no_warning_when_prior_was_empty(self, tmp_path):
        findings = self._call("(none yet)\n", "", tmp_path)
        assert findings == []

    def test_no_warning_when_prior_was_placeholder(self, tmp_path):
        findings = self._call("(none — auto-populated)\n", "", tmp_path)
        assert findings == []

    def test_no_warning_when_current_still_has_content(self, tmp_path):
        prior = "- **AMBIGUOUS [tag_downgrade]** § Q1. Concern: vague.\n"
        current = "- **AMBIGUOUS [tag_downgrade]** § Q1. Concern: vague.\n"
        findings = self._call(prior, current, tmp_path)
        assert findings == []

    def test_warning_when_prior_had_items_and_current_is_empty(self, tmp_path):
        prior = "### 2026-05-31T10:00:00\n- **AMBIGUOUS [stale_xref]** § Q2.\n"
        current = "(none yet)\n"
        findings = self._call(prior, current, tmp_path)
        assert len(findings) == 1
        assert findings[0].severity == "WARNING"
        assert "shrank" in findings[0].message

    def test_warning_when_prior_had_items_and_current_is_blank(self, tmp_path):
        prior = "- **AMBIGUOUS [tone_shift]** § Q3. Concern: hedging.\n"
        findings = self._call(prior, "", tmp_path)
        assert len(findings) == 1
        assert findings[0].severity == "WARNING"

    def test_no_warning_when_prior_only_has_headings(self, tmp_path):
        prior = "## Ambiguous Items\n\n"
        findings = self._call(prior, "", tmp_path)
        assert findings == []

    def test_validate_one_uses_injected_prior_content(self, tmp_path):
        """Dependency injection: pass prior_content directly — no git needed."""
        p = tmp_path / "doc.md"
        p.write_text(_MARKERED_RESEARCH, encoding="utf-8")
        # _MARKERED_RESEARCH doesn't have ambiguous_items region — skip to a real research doc
        from aido.doc_contract import create_stub

        stub = tmp_path / "research.md"
        create_stub(stub, kind="research", title="Test", repo_root=tmp_path / "nonexistent")
        # Inject a prior that had real items
        prior_items = "- **AMBIGUOUS [stale_xref]** § Q1. Concern: vague URL.\n"
        findings = _validate_one(stub, prior_content=prior_items)
        # Current stub has placeholder — should trigger warning
        assert any(f.severity == "WARNING" and "shrank" in f.message for f in findings)

    def test_validate_one_skip_check_when_prior_content_none(self, tmp_path):
        """Passing prior_content=None skips the preservation check entirely."""
        from aido.doc_contract import create_stub

        stub = tmp_path / "research.md"
        create_stub(stub, kind="research", title="Test", repo_root=tmp_path / "nonexistent")
        findings = _validate_one(stub, prior_content=None)
        # No preservation warning when explicitly skipped
        assert not any("shrank" in (f.message or "") for f in findings)

    def test_git_read_gracefully_skips_when_file_not_in_head(self, tmp_path):
        """`_read_prior_region_content` returns None for files not yet committed."""
        from aido.cli_doc_contract import _read_prior_region_content

        (tmp_path / ".git").mkdir()  # fake git repo root
        result = _read_prior_region_content(tmp_path / "nonexistent.md", "ambiguous_items")
        assert result is None

    def test_git_integration_detects_shrinkage(self, tmp_path, ai_harness_anchor):
        """Integration test: real git repo with two commits detects ambiguous drop."""
        import subprocess

        from aido.doc_contract import create_stub, write_region

        repo = tmp_path / "repo"
        repo.mkdir()
        subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.email", "t@t.com"],
            capture_output=True,
            check=False,
        )
        subprocess.run(
            ["git", "-C", str(repo), "config", "user.name", "Test"],
            capture_output=True,
            check=False,
        )

        # Create a stub with a real ambiguous_items entry
        stub = repo / "doc.md"
        create_stub(stub, kind="research", title="T", repo_root=repo / "nonexistent")
        amb_content = "### 2026-05-31\n- **AMBIGUOUS [stale_xref]** § Q1. Concern: vague.\n"
        write_region(stub, "ambiguous_items", amb_content, doc_kind="research")

        # Commit with the ambiguous items present
        subprocess.run(["git", "-C", str(repo), "add", "."], capture_output=True, check=False)
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-m", "add doc"], capture_output=True, check=False
        )

        # Now "resolve" by clearing the ambiguous_items region back to placeholder
        write_region(stub, "ambiguous_items", "(none yet)\n", doc_kind="research")

        # Validator should warn that items were dropped (using git HEAD for prior)
        import os

        old_dir = os.getcwd()
        os.chdir(repo)
        try:
            findings = _validate_one(stub)
        finally:
            os.chdir(old_dir)

        assert any(f.severity == "WARNING" and "shrank" in f.message for f in findings), (
            f"Expected shrinkage warning; got: {[f.message for f in findings]}"
        )
