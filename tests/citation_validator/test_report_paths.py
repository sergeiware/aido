"""Tests for path resolution and report metadata in verify-research-citations.py.

These cover the bugs we fixed:
- out_dir used to be hardcoded to Path("docs/research") and resolved relative to
  the caller's cwd, causing every project's report to overwrite the same location
  when invoked from Airflow.
- _git_checkpoint used to call `git rev-parse --show-toplevel` from the caller's
  cwd, which failed (exit 128) when the caller wasn't inside a git repo.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from aido.citation_validator import cli


@pytest.fixture(scope="module")
def validator_module():
    return cli


class TestResolveRepoRoot:
    """`_resolve_repo_root` must derive the repo from the target path, not cwd."""

    def test_returns_repo_root_for_path_inside_git_repo(self, validator_module, tmp_path):
        # Set up a temp git repo with a subdir
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subdir = tmp_path / "docs" / "research"
        subdir.mkdir(parents=True)
        resolved = validator_module._resolve_repo_root(subdir)
        # On macOS /tmp is a symlink to /private/tmp — compare resolved paths
        assert resolved.resolve() == tmp_path.resolve()

    def test_returns_none_for_path_outside_git_repo(self, validator_module, tmp_path):
        not_a_repo = tmp_path / "nothing"
        not_a_repo.mkdir()
        resolved = validator_module._resolve_repo_root(not_a_repo)
        assert resolved is None

    def test_ignores_callers_cwd(self, validator_module, tmp_path, monkeypatch):
        # Create a git repo at `repo_a` and a non-repo at `repo_b`.
        # Set cwd to `repo_b`. If the function uses cwd, it'll return None;
        # it should instead resolve from its argument → repo_a.
        repo_a = tmp_path / "a"
        repo_a.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=repo_a, check=True)
        repo_b = tmp_path / "b"
        repo_b.mkdir()
        monkeypatch.chdir(repo_b)
        target = repo_a / "sub"
        target.mkdir()
        resolved = validator_module._resolve_repo_root(target)
        assert resolved is not None
        assert resolved.resolve() == repo_a.resolve()


class TestRunSlug:
    """`_run_slug` derives filesystem-safe slugs from Airflow run_ids."""

    def test_normalizes_airflow_manual_run_id(self, validator_module):
        # Airflow manual run_id is ISO-8601 with colons and a timezone offset
        slug = validator_module._run_slug(
            "manual__2026-04-23T10:40:01+00:00", "2026-04-23T10:40:05.000000+00:00"
        )
        # No colons, plus-signs, slashes, or spaces — safe on every filesystem
        for bad in (":", "+", "/", "\\", " "):
            assert bad not in slug, f"slug must not contain {bad!r}; got {slug}"
        # Keeps the identifying content readable
        assert "2026-04-23" in slug
        assert slug.startswith("manual__")

    def test_falls_back_to_run_at_when_run_id_missing(self, validator_module):
        slug = validator_module._run_slug(None, "2026-04-23T14:22:00+00:00")
        assert slug.startswith("manual_")
        assert "2026-04-23" in slug
        for bad in (":", "+"):
            assert bad not in slug

    def test_empty_run_id_falls_back_to_run_at(self, validator_module):
        slug = validator_module._run_slug("", "2026-04-23T14:22:00+00:00")
        assert "2026-04-23" in slug

    def test_slug_is_deterministic_for_same_run_id(self, validator_module):
        s1 = validator_module._run_slug("abc:def+1", "2026-04-23T00:00:00+00:00")
        s2 = validator_module._run_slug("abc:def+1", "2026-04-23T00:00:00+00:00")
        assert s1 == s2

    def test_slug_differs_for_different_run_ids(self, validator_module):
        s1 = validator_module._run_slug("run-1", "2026-04-23T00:00:00+00:00")
        s2 = validator_module._run_slug("run-2", "2026-04-23T00:00:00+00:00")
        assert s1 != s2


class TestWriteReports:
    """`_write_reports` writes to `{out_dir}/citation-validation/` with per-run unique filenames."""

    def test_writes_under_citation_validation_subdir(self, validator_module, tmp_path):
        target = tmp_path / "some_project" / "docs" / "research"
        target.mkdir(parents=True)
        json_out, md_out = validator_module._write_reports(
            [], target, project="some_project", run_id="manual__test-run"
        )
        # Reports land in a `citation-validation/` sub-directory, not next to the source docs
        assert json_out.parent == target / "citation-validation"
        assert md_out.parent == target / "citation-validation"
        assert json_out.exists()
        assert md_out.exists()

    def test_filename_embeds_run_slug(self, validator_module, tmp_path):
        target = tmp_path / "p" / "docs" / "research"
        target.mkdir(parents=True)
        json_out, md_out = validator_module._write_reports(
            [], target, project="p", run_id="manual__2026-04-23T10:40:01+00:00"
        )
        # Filenames encode the run identity
        assert "validation-report_" in json_out.name
        assert "2026-04-23" in json_out.name
        assert json_out.name.endswith(".json")
        assert md_out.name.endswith(".md")
        # And they are filesystem-safe
        for bad in (":", "+"):
            assert bad not in json_out.name
            assert bad not in md_out.name

    def test_different_run_ids_do_not_overwrite(self, validator_module, tmp_path):
        """Regression from the old overwrite-in-place behavior: two runs in the
        same out_dir must produce two different files, not clobber each other."""
        target = tmp_path / "p" / "docs" / "research"
        target.mkdir(parents=True)
        j1, m1 = validator_module._write_reports([], target, project="p", run_id="r1")
        j2, m2 = validator_module._write_reports([], target, project="p", run_id="r2")

        assert j1 != j2
        assert m1 != m2
        assert j1.exists() and j2.exists()
        assert m1.exists() and m2.exists()

    def test_writes_with_different_out_dirs_do_not_collide(self, validator_module, tmp_path):
        """Regression: previously Path('docs/research') was used regardless of args.path,
        causing every project to overwrite the same file. Each project must get its own."""
        alpha = tmp_path / "alpha" / "docs" / "research"
        beta = tmp_path / "beta" / "docs" / "research"
        alpha.mkdir(parents=True)
        beta.mkdir(parents=True)

        j_alpha, _ = validator_module._write_reports([], alpha, project="alpha", run_id="r1")
        j_beta, _ = validator_module._write_reports([], beta, project="beta", run_id="r2")

        alpha_json = json.loads(j_alpha.read_text())
        beta_json = json.loads(j_beta.read_text())

        assert alpha_json["project"] == "alpha"
        assert beta_json["project"] == "beta"
        assert alpha_json["run_id"] == "r1"
        assert beta_json["run_id"] == "r2"
        assert alpha_json["out_dir"].endswith("alpha/docs/research/citation-validation")
        assert beta_json["out_dir"].endswith("beta/docs/research/citation-validation")

    def test_metadata_includes_run_at_project_run_id_and_slug(self, validator_module, tmp_path):
        target = tmp_path / "p" / "docs" / "research"
        target.mkdir(parents=True)
        j, _ = validator_module._write_reports(
            [], target, project="p", run_id="manual__2026-04-23T10:40:01+00:00"
        )

        data = json.loads(j.read_text())
        assert data["project"] == "p"
        assert data["run_id"] == "manual__2026-04-23T10:40:01+00:00"
        assert "run_slug" in data
        # Slug is filesystem-safe and appears in the filename
        for bad in (":", "+"):
            assert bad not in data["run_slug"]
        assert data["run_slug"] in j.name
        # run_at is ISO-format UTC
        assert "T" in data["run_at"] and ("+00:00" in data["run_at"] or "Z" in data["run_at"])

    def test_rewrite_with_same_run_id_creates_bak(self, validator_module, tmp_path):
        """Within a single run, incremental checkpointing rewrites the same pair
        of files — atomic_write still creates a .bak."""
        target = tmp_path / "p" / "docs" / "research"
        target.mkdir(parents=True)
        j1, _ = validator_module._write_reports([], target, project="p", run_id="r1")
        # Second write with the SAME run_id overwrites (checkpoint behavior)
        j2, _ = validator_module._write_reports([], target, project="p", run_id="r1")
        assert j1 == j2
        # .bak file created for each overwrite
        bak_files = list((target / "citation-validation").glob("*.bak"))
        assert bak_files, f"expected at least one .bak file, got {bak_files}"


class TestGitCheckpoint:
    """`_git_checkpoint` must survive being called from a non-git cwd."""

    def test_non_git_parent_is_skipped_not_errored(self, validator_module, tmp_path, caplog):
        # out path in a non-git directory
        md_out = tmp_path / "orphan" / "validation-report.md"
        md_out.parent.mkdir(parents=True)
        md_out.write_text("# stub", encoding="utf-8")
        # Should log and return without raising
        validator_module._git_checkpoint(md_out, 1, 1)
        # Verify no commit was created — there's no repo to commit to
        assert not (tmp_path / "orphan" / ".git").exists()

    def test_git_checkpoint_uses_repo_rooted_from_md_out(
        self, validator_module, tmp_path, monkeypatch
    ):
        """Regression: the `git rev-parse` call used to run from the script's
        cwd, not from md_out's parent. If the caller wasn't in a git repo,
        checkpoint failed with exit 128 even when the target WAS in a repo."""
        # Init git repo at target
        repo = tmp_path / "target_repo"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@t.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
        # Seed with a commit so HEAD exists
        (repo / "README.md").write_text("x")
        subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)

        research = repo / "docs" / "research"
        research.mkdir(parents=True)
        md_out = research / "validation-report.md"
        md_out.write_text("# fake report", encoding="utf-8")

        # Set caller cwd to a NON-git directory — the old bug would fail here
        outside = tmp_path / "outside"
        outside.mkdir()
        monkeypatch.chdir(outside)

        # Should succeed — uses md_out.parent to resolve repo root
        validator_module._git_checkpoint(md_out, 1, 1)

        # Verify a new commit landed on main
        log_output = subprocess.check_output(
            ["git", "-C", str(repo), "log", "--format=%s"], text=True
        )
        assert "citation validation checkpoint" in log_output
