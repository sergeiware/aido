"""Tests for the two-level aido config loader (T-01, TASK-0).

Derived from the T-01 acceptance criteria in
docs/plans/template-source-resolution.md: precedence (per-repo > projects-wide >
defaults), recognized-key filtering, projects_root resolution, and the two failure
paths (missing files skipped silently; malformed config raises a clear error).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from aido.aido_config import (
    DEFAULTS,
    AidoConfigError,
    load_ai_harness_source,
    load_canonical_vendor_published,
    load_config,
    load_doppler_config,
    load_doppler_project,
    projects_root,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root: Path) -> Path:
    """A repo dir with a `.git` directory marker."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """projects_root/  (projects-wide) + projects_root/myrepo/ (.git, per-repo).

    AIDO_PROJECT_ROOT is pointed at the repo so projects_root() resolves to its parent.
    Returns (projects_root_dir, repo_dir).
    """
    proot = tmp_path / "projects"
    repo = _make_repo(proot / "myrepo")
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    return proot, repo


def test_defaults_when_no_config_present(layout):
    """Neither config file present -> built-in defaults are returned verbatim."""
    _proot, repo = layout
    assert load_config(repo) == DEFAULTS


def test_default_canonical_source_is_project_template_first(layout):
    _proot, repo = layout
    assert load_config(repo)["canonical_source"] == "project-template-first"
    assert DEFAULTS["canonical_source"] == "project-template-first"


def test_default_fallback_notice_is_info(layout):
    _proot, repo = layout
    assert load_config(repo)["template_source_fallback_notice"] == "info"


def test_ai_harness_source_accepts_expected_remote_key(layout):
    _proot, repo = layout
    _write(
        repo / ".aido" / "config.yaml",
        "ai_harness_source:\n  mode: working-tree\n  expected_remote: https://github.com/acme/harness.git\n",
    )
    assert load_ai_harness_source(repo).expected_remote == "https://github.com/acme/harness.git"


def test_expected_remote_has_no_default(layout):
    _proot, repo = layout
    assert load_ai_harness_source(repo).expected_remote is None


@pytest.mark.parametrize(
    ("projects_key", "repo_key"),
    [
        ("ai_harness_source", "canonical_resource_source"),
        ("canonical_resource_source", "ai_harness_source"),
    ],
)
def test_canonical_source_uses_the_nearest_config_regardless_of_key(layout, projects_key, repo_key):
    proot, repo = layout
    _write(proot / ".aido/config.yaml", f"{projects_key}:\n  ref: refs/heads/main\n")
    source = (
        f"{repo_key}:\n"
        "  repository: ../canonical-source\n"
        "  ref: refs/tags/v1\n"
        "  expected_remote: https://github.com/example-org/canonical-source.git\n"
    )
    _write(repo / ".aido/config.yaml", source)

    configured = load_ai_harness_source(repo)
    assert configured.explicit
    assert configured.repository == Path("../canonical-source")
    assert configured.ref == "refs/tags/v1"
    assert configured.expected_remote == "https://github.com/example-org/canonical-source.git"


def test_config_validates_the_canonical_source_key(layout):
    _proot, repo = layout
    _write(repo / ".aido/config.yaml", "canonical_resource_source:\n  repository: ../source\n")

    with pytest.raises(AidoConfigError, match="missing required field 'ref'"):
        load_config(repo)


def test_canonical_vendor_published_defaults_false_and_requires_boolean(layout):
    _proot, repo = layout
    assert load_canonical_vendor_published(repo) is False
    _write(repo / ".aido" / "config.yaml", "canonical_vendor_published: true\n")
    assert load_canonical_vendor_published(repo) is True
    _write(repo / ".aido" / "config.yaml", "canonical_vendor_published: not-a-boolean\n")
    with pytest.raises(AidoConfigError, match="must be a boolean"):
        load_canonical_vendor_published(repo)


def test_doppler_project_precedence(layout, monkeypatch):
    monkeypatch.delenv("DOPPLER_PROJECT", raising=False)
    proot, repo = layout
    assert DEFAULTS["doppler_project"] is None
    assert load_doppler_project(repo) is None
    _write(proot / ".aido/config.yaml", "doppler_project: shared-project\n")
    assert load_doppler_project(repo) == "shared-project"
    _write(repo / ".aido/config.yaml", "doppler_project: repo-project\n")
    assert load_doppler_project(repo) == "repo-project"
    _write(repo / ".aido/config.yaml", "doppler_project: null\n")
    assert load_doppler_project(repo) is None


def test_doppler_project_requires_string_or_null(layout, monkeypatch):
    monkeypatch.delenv("DOPPLER_PROJECT", raising=False)
    _proot, repo = layout
    _write(repo / ".aido/config.yaml", "doppler_project: 123\n")
    with pytest.raises(AidoConfigError, match="doppler_project must be a string or null"):
        load_doppler_project(repo)


def test_doppler_config_precedence_and_validation(layout, monkeypatch):
    proot, repo = layout
    monkeypatch.delenv("DOPPLER_CONFIG", raising=False)
    assert load_doppler_config(repo) is None
    _write(proot / ".aido/config.yaml", "doppler_config: shared-config\n")
    assert load_doppler_config(repo) == "shared-config"
    _write(repo / ".aido/config.yaml", "doppler_config: repo-config\n")
    assert load_doppler_config(repo) == "repo-config"
    _write(repo / ".aido/config.yaml", "doppler_config: 123\n")
    with pytest.raises(AidoConfigError, match="doppler_config must be a string or null"):
        load_doppler_config(repo)
    monkeypatch.setenv("DOPPLER_CONFIG", "env-config")
    assert load_doppler_config(repo) == "env-config"


def test_per_repo_overrides_projects_wide_key_by_key(layout):
    """Per-repo wins on shared keys; projects-wide-only keys are inherited; unset keys default."""
    proot, repo = layout
    _write(
        proot / ".aido" / "config.yaml",
        "canonical_source: local-first\ntemplate_root: /from/projects-wide\n",
    )
    _write(
        repo / ".aido" / "config.yaml",
        "canonical_source: project-template-first\n",
    )
    cfg = load_config(repo)
    # shared key: per-repo wins
    assert cfg["canonical_source"] == "project-template-first"
    # projects-wide-only key: inherited
    assert cfg["template_root"] == "/from/projects-wide"
    # set in neither: default
    assert cfg["template_source_fallback_notice"] == "info"


def test_projects_wide_applies_when_no_per_repo(layout):
    proot, repo = layout
    _write(proot / ".aido" / "config.yaml", "canonical_source: local-first\n")
    assert load_config(repo)["canonical_source"] == "local-first"


def test_unknown_keys_ignored_not_errors(layout):
    _proot, repo = layout
    _write(
        repo / ".aido" / "config.yaml",
        "canonical_source: local-first\nbogus_key: 123\nanother: [1, 2]\n",
    )
    cfg = load_config(repo)
    assert cfg["canonical_source"] == "local-first"
    assert "bogus_key" not in cfg
    assert "another" not in cfg
    # recognized set unchanged
    assert set(cfg) == set(DEFAULTS)


def test_projects_root_from_env(tmp_path, monkeypatch):
    repo = tmp_path / "projects" / "somerepo"
    repo.mkdir(parents=True)
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    assert projects_root() == repo.resolve().parent


def test_projects_root_defaults_to_current_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.delenv("PROJECTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert projects_root() == tmp_path.resolve()


def test_missing_files_skipped_silently(layout):
    """Failure path: absent config at either level does not raise."""
    _proot, repo = layout
    # no files written anywhere
    cfg = load_config(repo)  # must not raise
    assert cfg == DEFAULTS


def test_malformed_yaml_raises_naming_the_file(layout):
    """Failure path: invalid YAML -> AidoConfigError naming the offending file."""
    _proot, repo = layout
    bad = repo / ".aido" / "config.yaml"
    _write(bad, "canonical_source: [unterminated\n")
    with pytest.raises(AidoConfigError) as exc:
        load_config(repo)
    assert str(bad) in str(exc.value)


def test_non_mapping_yaml_raises(layout):
    """A YAML document that is a list/scalar (not a mapping) is a clear error."""
    _proot, repo = layout
    bad = repo / ".aido" / "config.yaml"
    _write(bad, "- just\n- a\n- list\n")
    with pytest.raises(AidoConfigError, match="must be a YAML mapping"):
        load_config(repo)


def test_empty_config_file_is_treated_as_no_overrides(layout):
    """An empty (or comment-only) config file yields defaults, not an error."""
    _proot, repo = layout
    _write(repo / ".aido" / "config.yaml", "# only a comment\n")
    assert load_config(repo) == DEFAULTS


def test_per_repo_config_bounded_to_repo_root(tmp_path, monkeypatch):
    """The per-repo walk stops at the repo root and never picks up projects-wide config."""
    proot = tmp_path / "projects"
    repo = _make_repo(proot / "myrepo")
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    # projects-wide config sets local-first; repo has NO per-repo config
    _write(proot / ".aido" / "config.yaml", "canonical_source: local-first\n")
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    cfg = load_config(nested)
    # projects-wide value applies; the projects-wide file was NOT mistaken for per-repo
    assert cfg["canonical_source"] == "local-first"


def test_start_defaults_to_cwd(layout, monkeypatch):
    """load_config(None) resolves start from cwd."""
    _proot, repo = layout
    _write(repo / ".aido" / "config.yaml", "template_source_fallback_notice: warn\n")
    monkeypatch.chdir(repo)
    assert load_config()["template_source_fallback_notice"] == "warn"


# --- TASK-0: conventional anchor resolution from a linked worktree ---


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_given_a_worktree_project_root_when_loading_the_source_then_the_projects_root_sibling_is_used(
    tmp_path, monkeypatch
):
    """TASK-0: ``projects_root()`` is the *parent* of ``AIDO_PROJECT_ROOT``.

    ``aido`` sets that variable from the checkout holding the running package, so
    from a linked worktree it is ``<repo>/.worktrees/<slug>`` and the conventional
    anchor became ``<repo>/.worktrees/ai-harness`` — a path that never exists.
    The sibling must be recovered from the checkout's shared Git directory, the
    same way ``canonical_vendor`` already does.
    """
    projects = tmp_path / "projects"
    harness = projects / "ai-harness"
    harness.mkdir(parents=True)
    repo = projects / "consumer"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    worktree = repo / ".worktrees" / "wt"
    _git(repo, "worktree", "add", "-q", str(worktree))

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(worktree))
    assert load_ai_harness_source(worktree).repository == harness.resolve()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_given_no_sibling_checkout_when_loading_the_source_then_the_conventional_default_is_kept(
    tmp_path, monkeypatch
):
    """Recovery must not invent an anchor: with no sibling, the default is unchanged."""
    projects = tmp_path / "projects"
    repo = projects / "consumer"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    worktree = repo / ".worktrees" / "wt"
    _git(repo, "worktree", "add", "-q", str(worktree))

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(worktree))
    assert load_ai_harness_source(worktree).repository == repo / ".worktrees" / "ai-harness"


def test_platform_settings_are_read_at_call_time(layout, monkeypatch):
    from aido.aido_config import load_platform_settings
    from aido.optional_deps import MissingPlatformError, platform_env, require_platform

    _, repo = layout
    monkeypatch.chdir(repo)
    monkeypatch.syspath_prepend(str(repo))
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "default-target")
    monkeypatch.setenv("EXAMPLE_PLATFORM_DATABASE_URL", "configured-target")

    settings = load_platform_settings()
    assert settings.module is None
    assert settings.env_prefix == "AIDO_PLATFORM"
    assert settings.retention_entry_point_group == "ai_core.retention_adapters.projection"
    assert platform_env("DATABASE_URL") == "default-target"
    with pytest.raises(
        MissingPlatformError,
        match=r"^Example requires the optional platform integration package\.",
    ):
        require_platform("adapter", feature="Example")

    _write(repo / "example_platform" / "__init__.py", "")
    _write(repo / "example_platform" / "adapter.py", "value = 42\n")
    _write(
        repo / ".aido" / "config.yaml",
        "platform:\n"
        "  module: example_platform\n"
        "  env_prefix: EXAMPLE_PLATFORM\n"
        "  retention_entry_point_group: example.retention_adapters.projection\n",
    )
    assert require_platform("adapter", feature="Example").value == 42
    assert platform_env("DATABASE_URL") == "configured-target"
    assert load_platform_settings().retention_entry_point_group == (
        "example.retention_adapters.projection"
    )
