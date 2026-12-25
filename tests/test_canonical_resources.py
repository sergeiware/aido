"""T-02R regression coverage for canonical content resolution."""

from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from aido.aido_config import AidoConfigError, AiHarnessSource, load_ai_harness_source, load_config
from aido.canonical_resources import (
    CanonicalResourceError,
    ResolvedCanonical,
    _git_command,
    _GitBlob,
    _is_aido_self_read,
    _package_resource,
    _parse_remote_identity,
    _resolve_ssh_host_alias,
    _supports_no_lazy_fetch_flag,
    _validate_anchor_identity,
    canonical_resource_invocation,
    resolve_canonical,
)

RESOURCE = "procedures/task-authoring-standards.md"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    repo = projects / "consumer"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    return projects, repo


@pytest.fixture
def package_resource(tmp_path, monkeypatch):
    bundled = tmp_path / "package" / RESOURCE
    _write(bundled, "bundled canonical\n")

    def fallback(relpath: str) -> ResolvedCanonical:
        return ResolvedCanonical(bundled, "package", relpath)

    monkeypatch.setattr("aido.canonical_resources._package_resource", fallback)
    return bundled


def _source_config(repo: Path, yaml: str) -> None:
    _write(repo / ".aido" / "config.yaml", f"ai_harness_source:\n{yaml}")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture
def harness(layout) -> Path:
    projects, _repo = layout
    repo = projects / "ai-harness"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _write(repo / "docs" / RESOURCE, "from git\n")
    _write(
        repo / "docs" / "shared-canonical-manifest.txt",
        "# shared-canonical-manifest.txt\n",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "canonical")
    _git(repo, "remote", "add", "origin", "git@git.example.invalid:example-org/ai-harness.git")
    return repo


def test_absent_conventional_source_returns_package_and_triggers_notice(
    layout, package_resource, monkeypatch
):
    _projects, repo = layout
    events = []
    monkeypatch.setattr(
        "aido.canonical_resources.log.info", lambda *args, **kwargs: events.append((args, kwargs))
    )

    resolved = resolve_canonical(RESOURCE, start=repo)

    assert resolved.source == "package"
    assert resolved.read_text() == "bundled canonical\n"
    # The packaged OID/revision legitimately change on every `aido canonical-vendor update`,
    # so read them from the lock rather than hardcoding — a literal here fails on every
    # re-vendor for no real defect. Content correctness is already asserted byte-for-byte by
    # test_canonical_reader_migration.py against the upstream file; this test only checks that
    # the package-fallback notice carries the packaged provenance.
    # NB: the `package_resource` fixture monkeypatches `_package_resource` to a tmp_path, so
    # resolve the lock from the real installed package rather than through that indirection.
    import aido

    bundled_lock = Path(aido.__file__).parent / "_bundled_docs" / "canonical-vendor-lock.json"
    if not bundled_lock.is_file():
        bundled_lock = Path(aido.__file__).parent / "_public_docs" / "public-resources.json"
    lock = json.loads(bundled_lock.read_text(encoding="utf-8"))
    assert events == [
        (
            ("canonical_resource_package_fallback",),
            {
                "resource": RESOURCE,
                "source": "package",
                "resource_source": "package",
                "packaged_upstream_oid": lock["source"]["resolved_oid"],
                "packaged_upstream_revision": lock["source"]["revision_timestamp"],
            },
        )
    ]


def test_valid_working_tree_wins_without_considering_package(layout, package_resource, monkeypatch):
    projects, repo = layout
    tree = projects / "custom-ai-harness"
    _write(tree / "docs" / RESOURCE, "working tree\n")
    _write(
        tree / "docs" / "shared-canonical-manifest.txt",
        "# shared-canonical-manifest.txt\n",
    )
    _git(tree, "init", "-b", "main")
    _git(tree, "remote", "add", "origin", "https://git.example.invalid/example-org/ai-harness.git")
    _source_config(repo, "  mode: working-tree\n  path: " + str(tree) + "\n")
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda _path: pytest.fail("package fallback was considered"),
    )

    resolved = resolve_canonical(RESOURCE, start=repo)

    assert resolved.source == "ai-harness"
    assert resolved.read_bytes() == b"working tree\n"


def test_resolve_canonical_allow_package_fallback_false_raises_named_error_when_anchor_absent(
    layout, package_resource
):
    _projects, repo = layout
    with pytest.raises(CanonicalResourceError, match="ai-harness anchor"):
        resolve_canonical(RESOURCE, start=repo, allow_package_fallback=False)


def test_resolve_canonical_mode_kwarg_overrides_process_wide_config_for_this_call_only(
    layout, harness, package_resource
):
    _projects, repo = layout
    _source_config(
        repo,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )
    assert resolve_canonical(RESOURCE, start=repo, mode="working-tree").source == "ai-harness"
    assert resolve_canonical(RESOURCE, start=repo).source == "ai-harness"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (
            "git@git.example.invalid:example-org/aido.git",
            ("git.example.invalid", "example-org", "aido"),
        ),
        (
            "ssh://git@git.example.invalid/example-org/aido.git",
            ("git.example.invalid", "example-org", "aido"),
        ),
        (
            "https://git.example.invalid/example-org/aido",
            ("git.example.invalid", "example-org", "aido"),
        ),
    ],
)
def test_parse_remote_identity_handles_supported_forms(url, expected):
    assert _parse_remote_identity(url) == expected


def test_parse_remote_identity_returns_none_for_malformed_remote():
    assert _parse_remote_identity("not a remote") is None
    assert _parse_remote_identity("https://git.example.invalid/only-owner") is None


@pytest.fixture
def ssh_alias_config(tmp_path, monkeypatch):
    """Point `ssh -G` at a scratch config that maps aliases to real HostNames.

    Exercises the alias path through the actual SSH resolver rather than a mock, so
    the test fails if `_resolve_ssh_host_alias` stops parsing `ssh -G` correctly.
    `ssh -G` reads config and resolves nothing over the network, so this stays
    hermetic.
    """
    config = tmp_path / "ssh_config"
    config.write_text(
        "Host gh-owner-repo\n"
        "  HostName git.example.invalid\n"
        "  User git\n"
        "Host gl-owner-repo\n"
        "  HostName other.example.invalid\n"
        "  User git\n",
        encoding="utf-8",
    )
    real_run = subprocess.run

    def run_with_config(command, *args, **kwargs):
        if isinstance(command, list) and command[:2] == ["ssh", "-G"]:
            command = ["ssh", "-F", str(config), "-G", *command[2:]]
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr("aido.canonical_resources.subprocess.run", run_with_config)
    _resolve_ssh_host_alias.cache_clear()
    yield config
    _resolve_ssh_host_alias.cache_clear()


def test_parse_remote_identity_resolves_a_per_repo_ssh_host_alias(ssh_alias_config):
    # A multi-account setup gives every clone its own alias, so the remote URL never
    # spells `git.example.invalid`. Rejecting on the literal text failed every canonical read
    # on such a machine.
    assert _parse_remote_identity("git@gh-owner-repo:example-org/ai-harness.git") == (
        "git.example.invalid",
        "example-org",
        "ai-harness",
    )
    assert _parse_remote_identity("ssh://git@gh-owner-repo/example-org/aido.git") == (
        "git.example.invalid",
        "example-org",
        "aido",
    )


@pytest.mark.parametrize("mode", ["working-tree", "git-ref"])
def test_configured_canonical_source_checks_remote_identity(
    harness, layout, ssh_alias_config, mode
):
    _projects, repo = layout
    ref = "  ref: refs/heads/main\n" if mode == "git-ref" else ""
    _write(
        repo / ".aido" / "config.yaml",
        f"canonical_resource_source:\n  mode: {mode}\n"
        f"  repository: '{harness.as_posix()}'\n"
        f"  expected_remote: https://git.example.invalid/example-org/ai-harness.git\n{ref}",
    )
    _git(harness, "remote", "set-url", "origin", "git@gh-owner-repo:example-org/ai-harness.git")
    assert resolve_canonical(RESOURCE, start=repo).read_text() == "from git\n"

    _git(harness, "remote", "set-url", "origin", "git@gl-owner-repo:example-org/ai-harness.git")
    with pytest.raises(CanonicalResourceError, match="remote-identity factor"):
        resolve_canonical(RESOURCE, start=repo)


def test_validate_anchor_identity_ignores_git_hook_location_environment(
    harness, layout, monkeypatch
):
    """A valid anchor remains valid when a hook exports another repo's GIT_DIR."""
    _projects, consumer = layout
    _git(consumer, "init", "-b", "main")
    _git(consumer, "remote", "add", "origin", "git@git.example.invalid:example-org/aido.git")
    monkeypatch.setenv("GIT_DIR", str(consumer / ".git"))

    assert _validate_anchor_identity(harness)


def test_is_aido_self_read_uses_checkout_layout_without_remote(tmp_path):
    _git(tmp_path, "init", "-b", "main")
    assert not _is_aido_self_read(tmp_path)
    _write(tmp_path / "src" / "aido" / "canonical_resources.py", "")
    assert _is_aido_self_read(tmp_path)


def test_is_aido_self_read_true_for_none_path_or_no_git_repository(tmp_path):
    assert _is_aido_self_read(None)
    assert _is_aido_self_read(tmp_path)


def test_missing_file_from_valid_source_falls_back_and_notices(
    layout, package_resource, monkeypatch
):
    projects, repo = layout
    tree = projects / "custom-ai-harness"
    tree.mkdir()
    _source_config(repo, "  mode: working-tree\n  path: " + str(tree) + "\n")
    events = []
    monkeypatch.setattr(
        "aido.canonical_resources.log.info", lambda *args, **kwargs: events.append(args)
    )

    assert resolve_canonical(RESOURCE, start=repo).source == "package"
    assert events == [("canonical_resource_package_fallback",)]


def test_missing_file_from_valid_git_source_falls_back(layout, harness, package_resource):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )

    assert resolve_canonical("research/prompts/TEMPLATE.md", start=consumer).source == "package"


@pytest.mark.parametrize(
    "source, expected",
    [
        ("  mode: working-tree\n  path: /does/not/exist\n", "working-tree path/root"),
        (
            "  mode: git-ref\n  repository: /does/not/exist\n  ref: refs/heads/main\n",
            "repository/root",
        ),
    ],
)
def test_invalid_explicit_source_names_config_and_never_falls_back(
    layout, package_resource, monkeypatch, source, expected
):
    _projects, repo = layout
    _source_config(repo, source)
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda _path: pytest.fail("invalid explicit source fell back"),
    )

    with pytest.raises(CanonicalResourceError, match=expected):
        resolve_canonical(RESOURCE, start=repo)


def test_invalid_explicit_git_ref_names_config_and_never_falls_back(
    harness, package_resource, layout, monkeypatch
):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: not-a-ref\n",
    )
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda _path: pytest.fail("invalid explicit source fell back"),
    )
    with pytest.raises(CanonicalResourceError, match="selector"):
        resolve_canonical(RESOURCE, start=consumer)


def test_unallowlisted_input_is_rejected_before_path_join(layout):
    _projects, repo = layout
    with pytest.raises(CanonicalResourceError, match="not allowlisted"):
        resolve_canonical("../../secret", start=repo)


def test_missing_package_resource_names_resource_and_does_not_use_arbitrary_path(monkeypatch):
    monkeypatch.setattr(
        "aido.canonical_resources.resources.files", lambda _package: Path("/absent")
    )
    with pytest.raises(CanonicalResourceError, match=RESOURCE):
        _package_resource(RESOURCE)


@pytest.mark.parametrize(
    "yaml, expected",
    [
        ("  bogus: value\n", "unknown key"),
        ("  mode: surprise\n", "unknown mode"),
        ("  mode: git-ref\n", "missing required field 'ref'"),
        ("  mode: git-ref\n  ref: refs/heads/main\n  path: /tmp/x\n", "conflicting field 'path'"),
        ("  mode: working-tree\n  ref: refs/heads/main\n", "conflicting field 'ref'"),
        ("  mode: working-tree\n  repository: /one\n  root: /two\n", "conflicting 'repository'"),
    ],
)
def test_source_schema_rejects_each_invalid_shape(layout, yaml, expected):
    _projects, repo = layout
    _source_config(repo, yaml)
    with pytest.raises(AidoConfigError, match=expected):
        load_config(repo)


def test_source_schema_defaults_conventional_repository_for_both_modes(layout):
    projects, repo = layout
    source = load_ai_harness_source(repo)
    assert (source.mode, source.ref, source.repository) == (
        "git-ref",
        "refs/heads/main",
        projects / "ai-harness",
    )

    _source_config(repo, "  mode: working-tree\n")
    source = load_ai_harness_source(repo)
    assert source.mode == "working-tree"
    assert source.repository == projects / "ai-harness"


def test_working_tree_uses_exact_configured_path_not_cwd(layout, package_resource, monkeypatch):
    projects, repo = layout
    configured = projects / "configured"
    cwd_tree = projects / "cwd"
    _write(configured / "docs" / RESOURCE, "configured\n")
    _write(cwd_tree / "docs" / RESOURCE, "cwd\n")
    _source_config(repo, "  mode: working-tree\n  path: " + str(configured) + "\n")
    monkeypatch.chdir(cwd_tree)

    assert resolve_canonical(RESOURCE, start=repo).read_text() == "configured\n"


def test_git_ref_reads_fixed_commit_raw_blob_and_sha256(harness, package_resource, layout):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )

    resolved = resolve_canonical(RESOURCE, start=consumer)

    assert resolved.source == "ai-harness"
    assert resolved.read_bytes() == b"from git\n"
    assert resolved.sha256 == hashlib.sha256(b"from git\n").hexdigest()
    _write(harness / "docs" / RESOURCE, "uncommitted working tree\n")
    assert resolved.read_text() == "from git\n"


def test_git_ref_is_pinned_once_for_the_entire_invocation(
    harness, package_resource, layout, monkeypatch
):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )
    from aido import canonical_resources

    original = canonical_resources._git_command
    calls: list[tuple[str, ...]] = []

    def recording_git_command(repository, *args, **kwargs):
        calls.append(args)
        return original(repository, *args, **kwargs)

    monkeypatch.setattr(canonical_resources, "_git_command", recording_git_command)
    with canonical_resource_invocation():
        first = resolve_canonical(RESOURCE, start=consumer)
        _write(harness / "docs" / RESOURCE, "from moved ref\n")
        _git(harness, "add", ".")
        _git(harness, "commit", "-m", "advance main")
        second = resolve_canonical(RESOURCE, start=consumer)

    assert first.read_bytes() == second.read_bytes() == b"from git\n"
    assert sum(args[:3] == ("rev-parse", "--verify", "--end-of-options") for args in calls) == 1


@pytest.mark.parametrize(
    "selector",
    [
        "HEAD",
        "main",
        "refs/heads/main~1",
        "refs/heads/main^",
        "main..other",
        "HEAD@{1}",
        "ORIG_HEAD",
    ],
)
def test_git_ref_rejects_unsafe_or_ambiguous_selector_before_object_read(
    harness, package_resource, layout, selector
):
    _projects, consumer = layout
    _source_config(
        consumer, "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: " + selector + "\n"
    )
    with pytest.raises(CanonicalResourceError, match="selector"):
        resolve_canonical(RESOURCE, start=consumer)


def test_git_ref_accepts_full_oid(harness, package_resource, layout):
    _projects, consumer = layout
    oid = _git(harness, "rev-parse", "HEAD")
    _source_config(
        consumer, "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: " + oid + "\n"
    )
    assert resolve_canonical(RESOURCE, start=consumer).read_text() == "from git\n"


def test_missing_permitted_git_ref_names_ref_and_does_not_fallback(
    harness, package_resource, layout, monkeypatch
):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/missing\n",
    )
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda _path: pytest.fail("unexpected fallback"),
    )
    with pytest.raises(CanonicalResourceError, match="refs/heads/missing"):
        resolve_canonical(RESOURCE, start=consumer)


def test_default_source_integrity_failure_never_falls_back(layout, package_resource, monkeypatch):
    projects, consumer = layout
    source = AiHarnessSource("git-ref", projects / "ai-harness", "refs/heads/main", explicit=False)
    monkeypatch.setattr("aido.canonical_resources.load_ai_harness_source", lambda _start: source)
    monkeypatch.setattr(
        "aido.canonical_resources._read_ai_harness",
        lambda *_args: (_ for _ in ()).throw(CanonicalResourceError("integrity failure")),
    )
    monkeypatch.setattr(
        "aido.canonical_resources._package_resource",
        lambda _path: pytest.fail("default integrity failure fell back"),
    )

    with pytest.raises(CanonicalResourceError, match="integrity failure"):
        resolve_canonical(RESOURCE, start=consumer)


def test_git_read_rejects_symlink_and_lfs_pointer(harness, package_resource, layout):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )
    target = harness / "docs" / RESOURCE
    target.unlink()
    target.symlink_to("elsewhere.md")
    _write(harness / "docs" / "procedures" / "elsewhere.md", "target\n")
    _git(harness, "add", "-A")
    _git(harness, "commit", "-m", "symlink")
    with pytest.raises(CanonicalResourceError, match="ordinary Git blob"):
        resolve_canonical(RESOURCE, start=consumer)

    target.unlink()
    _write(
        target,
        "version https://git-lfs.github.com/spec/v1\noid sha256:" + "a" * 64 + "\nsize 12\n",
    )
    _git(harness, "add", "-A")
    _git(harness, "commit", "-m", "lfs pointer")
    with pytest.raises(CanonicalResourceError, match="LFS pointer"):
        resolve_canonical(RESOURCE, start=consumer)


def test_git_capability_failure_names_no_lazy_fetch(harness, package_resource, layout, monkeypatch):
    _projects, consumer = layout
    _source_config(
        consumer,
        "  mode: git-ref\n  repository: " + str(harness) + "\n  ref: refs/heads/main\n",
    )
    monkeypatch.setattr(
        "aido.canonical_resources._git_capability",
        lambda _repo: (_ for _ in ()).throw(
            CanonicalResourceError("Git capability preflight failed for --no-lazy-fetch")
        ),
    )
    with pytest.raises(CanonicalResourceError, match="--no-lazy-fetch"):
        resolve_canonical(RESOURCE, start=consumer)


def test_git_object_commands_disable_lazy_fetch_and_replacement_objects(harness, monkeypatch):
    seen = {}

    def run(args, **kwargs):
        seen["args"] = args
        seen["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr("aido.canonical_resources._supports_no_lazy_fetch_flag", lambda: True)
    monkeypatch.setattr("aido.canonical_resources.subprocess.run", run)
    _git_command(harness, "cat-file", "blob", "deadbeef")

    assert "--no-replace-objects" in seen["args"]
    assert "--no-lazy-fetch" in seen["args"]
    assert seen["env"]["GIT_NO_LAZY_FETCH"] == "1"


def test_git_object_commands_omit_the_flag_when_git_does_not_support_it(harness, monkeypatch):
    """git 2.43 rejects `--no-lazy-fetch` with exit 129, failing every canonical read.

    The env var carries the same intent for versions that honour it, so it stays set
    unconditionally; only the argv flag is dropped.
    """
    seen = {}

    def run(args, **kwargs):
        seen["args"] = args
        seen["env"] = kwargs["env"]
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr("aido.canonical_resources._supports_no_lazy_fetch_flag", lambda: False)
    monkeypatch.setattr("aido.canonical_resources.subprocess.run", run)
    _git_command(harness, "cat-file", "blob", "deadbeef")

    assert "--no-lazy-fetch" not in seen["args"]
    assert "--no-replace-objects" in seen["args"]
    assert seen["env"]["GIT_NO_LAZY_FETCH"] == "1"


def test_no_lazy_fetch_probe_reflects_the_real_git_exit_status(monkeypatch):
    """The capability probe must be the discriminator, not an assumption.

    Verified against real Git: `git --no-lazy-fetch --version` exits 0 where the flag
    exists and 129 ("unknown option") where it does not.
    """
    for returncode, expected in ((0, True), (129, False)):
        _supports_no_lazy_fetch_flag.cache_clear()
        # Bind the loop variable as a default: a bare closure over `returncode`
        # would read whatever the loop last assigned, so both iterations would probe
        # the same status and the second case would never actually be exercised.
        monkeypatch.setattr(
            "aido.canonical_resources.subprocess.run",
            lambda *a, _rc=returncode, **k: SimpleNamespace(returncode=_rc, stdout=b"", stderr=b""),
        )
        assert _supports_no_lazy_fetch_flag() is expected
    _supports_no_lazy_fetch_flag.cache_clear()


def test_read_interfaces_and_as_file_are_available_for_selected_resource(tmp_path):
    path = tmp_path / "resource.md"
    path.write_text("content\n", encoding="utf-8")
    resolved = ResolvedCanonical(path, "ai-harness", RESOURCE)
    assert resolved.read_text() == "content\n"
    assert resolved.read_bytes() == b"content\n"
    with resolved.as_file() as materialized:
        assert materialized.read_text(encoding="utf-8") == "content\n"


def test_read_method_failures_name_selected_resource(monkeypatch):
    class Broken(_GitBlob):
        def read_text(self, *args, **kwargs):
            raise UnicodeDecodeError("utf-8", b"x", 0, 1, "bad")

        def read_bytes(self):
            raise OSError("broken")

    resolved = ResolvedCanonical(Broken("bad", b"x"), "package", RESOURCE)
    with pytest.raises(CanonicalResourceError, match=RESOURCE):
        resolved.read_text()
    with pytest.raises(CanonicalResourceError, match=RESOURCE):
        resolved.read_bytes()

    @contextmanager
    def broken_as_file(_resource):
        raise OSError("cannot materialize")
        yield Path("unused")

    monkeypatch.setattr("aido.canonical_resources.resources.as_file", broken_as_file)
    with (
        pytest.raises(CanonicalResourceError, match="materialize.*" + RESOURCE),
        resolved.as_file(),
    ):
        pass


def test_as_file_materialization_lifetime_failure_names_selected_resource(tmp_path, monkeypatch):
    path = tmp_path / "resource.md"
    path.write_text("content", encoding="utf-8")
    resolved = ResolvedCanonical(path, "package", RESOURCE)

    @contextmanager
    def closing_failure(_resource):
        yield path
        raise OSError("materialized path disappeared")

    monkeypatch.setattr("aido.canonical_resources.resources.as_file", closing_failure)
    with (
        pytest.raises(CanonicalResourceError, match="maintain.*" + RESOURCE),
        resolved.as_file(),
    ):
        pass
