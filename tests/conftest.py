"""Shared pytest fixtures for orchestrator tests.

Provides:
- test_config: a stable ResearchConfig loaded from fixtures/test_config.yaml
- config_dir: path to the real configs directory (for structural validation)
- make_cli_response: factory for building CLIResponse objects
- mock_invoke_claude / mock_invoke_gemini: pre-configured mocks for node testing
- tmp_report: a temporary report file path for nodes that write to disk
- assert_no_worktree_changes: session-scoped guard (TASK-0/146) — fails if subprocess
  integration tests leak git changes (stray build/* branches or test-identity commits);
  robust to concurrent edits to the shared worktree by another session
- _aido_home_isolation: redirect AIDO_HOME per test
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from tests._basetemp import is_inside_repo

# CLIResponse/load_research_config are imported lazily inside the fixtures that
# use them (below), not at module level: the package-artifact-check CI job
# collects tests/test_package_artifact_isolation.py without installing aido's
# runtime dependencies (uv pip install --no-deps), and pytest always imports
# every conftest.py in a collected test's directory chain regardless of which
# test module it's collecting -- a module-level import here broke that job's
# collection with ModuleNotFoundError: structlog.

# Several autouse fixtures below import aido submodules that pull in the full
# runtime dependency stack (structlog, httpx, ...), all installed together by
# a real `uv sync`/`uv pip install .` -- so one marker package's presence is a
# reliable proxy for "the rest are installed too". Used to make those
# fixtures no-op in package-artifact-check's restricted venv, where nothing
# in the collected test module could reach the code path they guard anyway.
_AIDO_RUNTIME_DEPS_INSTALLED = find_spec("structlog") is not None


@pytest.fixture(autouse=True)
def _synthetic_platform_integration(request, monkeypatch, tmp_path):
    """Supply only the platform contracts exercised by marked tests."""
    if request.node.get_closest_marker("requires_platform_integration") is None:
        return

    config = tmp_path / ".aido" / "config.yaml"
    config.parent.mkdir()
    config.write_text("platform:\n  module: example_platform\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))

    package = ModuleType("example_platform")
    package.__path__ = []
    substrate = ModuleType("example_platform.substrate")
    substrate.__path__ = []
    package.substrate = substrate
    modules = {
        "domains": {
            "DomainSpec": lambda **kwargs: SimpleNamespace(**{"retention": None, **kwargs}),
            "RelationSpec": lambda name, **kwargs: SimpleNamespace(
                **{"name": name, "update_columns": frozenset(), **kwargs}
            ),
            "RetentionSpec": SimpleNamespace,
            "register_domain": lambda name, spec: None,
            "register_retention_adapter": (
                lambda name, version, adapter, *, kind: f"{kind}:{name}@{version}"
            ),
        },
        "relational": {"relational": None},
        "relational_crud": {"Order": lambda column: column, "select_rows": None},
        "disk_guard": {"require_write_capacity": None},
    }
    for name, attrs in modules.items():
        module = ModuleType(f"example_platform.substrate.{name}")
        module.__dict__.update(attrs)
        setattr(substrate, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for module in (package, substrate):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def pytest_addoption(parser: pytest.Parser, pluginmanager: pytest.PytestPluginManager) -> None:
    if not pluginmanager.hasplugin("fleet_testkit"):
        parser.addini("testkit_enabled", "Enable the optional fleet process guard", type="bool")


def pytest_configure(config: pytest.Config) -> None:
    """Keep scratch roots outside the repo, with or without the fleet plugin."""
    repo_root = Path(__file__).resolve().parent.parent
    requested = config.option.basetemp
    if requested:
        if is_inside_repo(Path(requested), repo_root):
            raise pytest.UsageError(
                f"--basetemp must be OUTSIDE the repo (got {Path(requested).resolve()}, "
                f"repo {repo_root.resolve()}); a tmp base inside the repo lets tests' "
                "git operations corrupt the working tree."
            )
        return
    # Leave allocation to the fleet plugin when active, regardless of hook order.
    if config.pluginmanager.hasplugin("fleet_testkit_temproot"):
        return
    # Use a fresh wrapper so pytest never deletes a reused directory.
    tmp_root = Path(tempfile.gettempdir())
    if is_inside_repo(tmp_root, repo_root):
        raise pytest.UsageError("The system temporary directory must be OUTSIDE the repo")
    wrapper = Path(tempfile.mkdtemp(prefix="aido-pytest-", dir=tmp_root))

    def cleanup_wrapper() -> None:
        # Preserve deliberately requested failure evidence (the repo uses "failed").
        # Use tmp_path_retention_policy=none for cleanup even after a failed session.
        session = config.pluginmanager.get_plugin("session")
        if (
            session is not None
            and session.testsfailed
            and config.getini("tmp_path_retention_policy") != "none"
        ):
            return
        shutil.rmtree(wrapper)

    config.add_cleanup(cleanup_wrapper)
    config.option.basetemp = str(wrapper / "tests")


# --- TASK-0/146: subprocess integration test worktree-dirty guard ---

# Git author identities the test suite uses when it (incorrectly) commits to a
# real repo — the TASK-0/51 leak signature. A *real* concurrent session commits
# as the actual developer, so filtering on these identities makes the guard immune
# to concurrent same-worktree activity.
_TEST_GIT_AUTHORS = (r"test@test[.]com", r"t@t[.]com")


def _git_build_branches(path: Path) -> set[str]:
    """Return the set of stray ``build/*`` branches (aido-go's per-task branches).

    Real sessions never create ``build/*`` branches during a pytest run, so a new
    one is an unambiguous test leak regardless of concurrent activity.
    """
    try:
        result = subprocess.run(
            ["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/build/"],
            cwd=str(path),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return {ln.strip() for ln in result.stdout.splitlines() if ln.strip()}
    except (OSError, subprocess.SubprocessError):
        return set()


def _git_test_authored_commits(path: Path) -> set[str]:
    """Return SHAs (across all refs) of commits authored by a known test identity.

    A subprocess test that ran ``git commit`` against a real repo leaves
    a commit authored by the test identity. Diffing this set before/after the
    session catches that leak while ignoring legitimate commits from a concurrent
    real session (different author) and ignoring HEAD movement entirely.
    """
    args = ["git", "log", "--all", "--pretty=%H"]
    for author in _TEST_GIT_AUTHORS:
        args += ["--author", author]
    try:
        result = subprocess.run(
            args, cwd=str(path), capture_output=True, text=True, timeout=20, check=False
        )
        return {ln.strip() for ln in result.stdout.splitlines() if ln.strip()}
    except (OSError, subprocess.SubprocessError):
        return set()


def _capture_worktree_leak_signature(path: Path) -> dict:
    """Snapshot the test-attributable git-leak signatures for the repo at *path*.

    Deliberately ignores raw working-tree status (unstaged edits, untracked files):
    those are indistinguishable from a concurrent session's / developer's edits in
    the shared worktree and are already prevented for tests by the
    ``_aido51_sandbox_project_root`` autouse fixture + production code that raises
    on an empty ``AIDO_PROJECT_ROOT``.
    """
    return {
        "build_branches": _git_build_branches(path),
        "test_commits": _git_test_authored_commits(path),
    }


def _detect_worktree_leaks(before: dict, after: dict) -> list[str]:
    """Return human-readable descriptions of NEW test-caused git leaks, else []."""
    leaks: list[str] = []
    new_branches = set(after.get("build_branches", set())) - set(
        before.get("build_branches", set())
    )
    if new_branches:
        leaks.append(f"stray build/* branches created by tests: {sorted(new_branches)}")
    new_commits = set(after.get("test_commits", set())) - set(before.get("test_commits", set()))
    if new_commits:
        leaks.append(
            f"{len(new_commits)} commit(s) authored by a test identity "
            f"{_TEST_GIT_AUTHORS} leaked into the repo: {sorted(new_commits)}"
        )
    return leaks


@pytest.fixture(scope="session", autouse=True)
def assert_no_worktree_changes():
    """Guard: verify subprocess integration tests don't leak git changes.

    Compares *test-attributable* git-leak signatures (stray ``build/*`` branches +
    test-identity-authored commits) before and after the session — NOT the raw
    worktree status. This catches the TASK-0/51 leak class (subprocess tests
    running git with the wrong cwd) while remaining robust to concurrent edits to
    the shared worktree by another session or the developer: such edits
    show only as unstaged/untracked changes and as commits by a non-test author,
    which this guard intentionally ignores.
    """
    worktree_root = Path(__file__).parent.parent
    before = _capture_worktree_leak_signature(worktree_root)
    yield
    after = _capture_worktree_leak_signature(worktree_root)
    leaks = _detect_worktree_leaks(before, after)
    if leaks:
        raise AssertionError(
            "Subprocess integration tests leaked git changes into the worktree!\n"
            + "\n".join(f"  - {leak}" for leak in leaks)
            + "\nFix: ensure subprocess tests use AIDO_PROJECT_ROOT=tmp_path and unset GIT_* env vars."
        )


# --- TASK-0: shared bare repo config leak guard ---


def _find_aido_bare_repo() -> Path | None:
    """Return the shared bare repo path (.git) for this aido checkout, or None."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        git_path = parent / ".git"
        if git_path.is_file():
            # Worktree: .git is a file containing 'gitdir: /path/to/.git/worktrees/<name>'
            try:
                line = git_path.read_text().strip()
                if line.startswith("gitdir:"):
                    worktree_git = Path(line.split(":", 1)[1].strip())
                    if "worktrees" in worktree_git.parts:
                        idx = worktree_git.parts.index("worktrees")
                        return Path(*worktree_git.parts[:idx])
            except (OSError, ValueError):
                pass
        elif git_path.is_dir():
            return git_path
    return None


@pytest.fixture(autouse=True)
def _aido49_shared_repo_config_snapshot():
    """Guard against TASK-0 test-isolation leaks into the shared bare repo.

    A leaky test that called ``go_graph.commit_changes`` without a properly
    scoped ``AIDO_PROJECT_ROOT`` would write ``user.name = Test`` /
    a test author email to the shared bare repo's config and
    create leaked branches (``build/main/ag-1`` etc.).

    The primary fix is in ``_run_cmd`` — it now raises on empty
    ``project_root``. This fixture is belt-and-suspenders: snapshots the
    shared bare repo's config before each test and restores it after, so
    any remaining leak is automatically healed at teardown rather than
    persisting across the session.
    """
    bare = _find_aido_bare_repo()
    if bare is None:
        yield
        return

    config_path = bare / "config"
    original = config_path.read_bytes() if config_path.exists() else None

    try:
        yield
    finally:
        # Heal a leaked config write, but never let the heal itself break a test:
        # in the shared-worktree concurrent-session model a git operation may be
        # mid-replacing .git/config (lock + rename) during teardown, making the
        # read/write race. This fixture is belt-and-suspenders, not a correctness
        # gate, so swallow I/O errors here (TASK-0 — same flake class as the
        # worktree guard).
        try:
            if original is not None and config_path.exists():
                current = config_path.read_bytes()
                if current != original:
                    config_path.write_bytes(original)
        except OSError:
            pass


# --- TASK-0: redirect AIDO_HOME to isolate tests from real ~/.aido/ ---


@pytest.fixture(autouse=True)
def _aido_home_isolation(tmp_path_factory, monkeypatch):
    """Redirect AIDO_HOME to a per-test temp dir.

    Prevents tests from opening the real ~/.aido/checkpoints.db (which can be
    gigabytes of accumulated research run state) and from writing logs/status
    files to the real data dir.
    """
    aido_home = tmp_path_factory.mktemp("aido_home")
    monkeypatch.setenv("AIDO_HOME", str(aido_home))
    monkeypatch.setenv("AIDO_DATA_DIR", str(aido_home))
    if _AIDO_RUNTIME_DEPS_INSTALLED:
        import aido.cli_backends as backends

        # These paths are cached at import time, before per-test AIDO_HOME is set.
        # Redirect them too so helper tests cannot write to the real user home.
        for attribute, directory in (
            ("_HOT_CONFIG_DIR", "hot-config"),
            ("_STATUS_DIR", "status"),
            ("_LOG_DIR", "logs"),
            ("_NODE_IO_DIR", "node-io"),
            ("_PAUSE_DIR", "pause"),
        ):
            monkeypatch.setattr(backends, attribute, str(aido_home / directory))
    # TASK-0 T-a: redirecting AIDO_HOME per-test breaks the dep-hash cache in
    # cli._check_deps_and_auto_update() (cache lives under _aido_data_dir()), so
    # every main()-calling test would otherwise shell out to `uv pip install -e`
    # (~0.7s each) AND mutate the shared .venv. Disable the auto-reinstall check.
    monkeypatch.setenv("AIDO_NO_DEP_CHECK", "1")
    yield aido_home


@pytest.fixture(autouse=True)
def _aido_db_env_isolation(monkeypatch, tmp_path_factory):
    """Strip all substrate DSNs and give each test its own hermetic SQLite engine.

    A leaked ``AIDO_DB_DSN`` / ``AIDO_PLATFORM_DATABASE_URL`` from a dev shell or CI sandbox
    would make hermetic tests write to the live substrate. Strip every DB-routing var
    to a clean slate, then set ``AIDO_TEST_DB_URL`` — the test-harness-only, lowest-
    precedence SQLite opt-in (TASK-0 T-04) — to a fresh per-test file. This replaces
    the removed silent ``~/.aido/reflection.db`` fallback with an *explicit* opt-in, so
    production (which never sets ``AIDO_TEST_DB_URL``) fails fast on a missing DSN while
    tests get a real, schema-initialized SQLite DB. Tests that assert the resolver's
    Postgres-only fail-fast strip ``AIDO_TEST_DB_URL`` themselves.
    """
    if _AIDO_RUNTIME_DEPS_INSTALLED:
        from aido.optional_deps import platform_env_name

        for suffix in ("DATABASE_URL", "ADMIN_DATABASE_URL"):
            monkeypatch.delenv(platform_env_name(suffix), raising=False)

    for var in (
        "AIDO_DB_DSN",
        "AIDO_USAGE_DB_PATH",
        "AIDO_USAGE_BACKEND",
        "AIDO_PLATFORM_DATABASE_URL",
        "AIDO_PLATFORM_ADMIN_DATABASE_URL",
        "AIDO_DB_SCHEMA",
        "AIDO_TEST_DB_URL",
    ):
        monkeypatch.delenv(var, raising=False)
    test_db = tmp_path_factory.mktemp("aido_db") / "reflection.db"
    monkeypatch.setenv("AIDO_TEST_DB_URL", f"sqlite:///{test_db}")


@pytest.fixture(autouse=True)
def _aido_credit_floor_check_available(monkeypatch):
    """Open the paid Gemini route's credit floor gate for every test.

    The real guard reads a per-host config and spend ledger and fails closed without them.
    Tests that exercise route selection assume headroom; tests of the guard itself
    (``test_gemini_credit.py``) restore the real function and supply a tmp config.
    """
    monkeypatch.setattr("aido.gemini_credit.paid_route_allowed", lambda: True)


@pytest.fixture(autouse=True)
def _aido_billing_route_env_isolation(monkeypatch):
    """Strip every machine-identity and provider-route var so auth is env-independent.

    ``machine_profile.detect_profile()`` reads the configured machine identity.
    Auth selects metered routes using profile policy and explicit provider flags.
    Strip ambient configuration here so each test controls its own inputs,
    including cases that check whether credentials alone can authorize billing.

    This is the same hazard class as the ``GIT_*`` leak below and is fixed the same
    way — once, at the process boundary, rather than by per-test ``delenv`` discipline
    that every new test has to remember (the mode that already failed twice; see the
    fleet testing rule). Tests asserting a specific profile or route set what they
    need with ``monkeypatch.setenv`` after this fixture runs.

    The Bedrock region and AWS credential-chain vars are stripped too: the region vars
    decide which endpoint ``_BedrockBackend`` targets, and the credential vars make
    ``bedrock_configured()`` true. On the SageMaker space credentials arrive through
    ``AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`` (a container role) with no access-key
    vars at all, so scrubbing only the key pair would leave the leak in place.
    """
    for var in (
        # Clear both sources so a provisioned host cannot classify a test run.
        "AIDO_MACHINE_ID",
        "AIDO_MACHINE_ID_FILE",
        "AI_CLI_HOST",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_FOUNDRY_API_KEY",
        "ANTHROPIC_FOUNDRY_API_KEY_1",
        "ANTHROPIC_FOUNDRY_BASE_URL",
        "ANTHROPIC_VERTEX_PROJECT_ID",
        "ANTHROPIC_VERTEX_REGION",
        "CLOUD_ML_REGION",
        "AIDO_CLAUDE_BACKEND",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        # The gateway requires a route choice and separate credential variables.
        "AI_PROVIDER_CODEX",
        "CODEX_AUTH_MODE",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_KEY_2",
        "AZURE_OPENAI_BASE_URL",
        # Citation contact settings must be supplied by their tests.
        "AIDO_CITATION_CONTACT_EMAIL",
        # An AWS credential chain can be present without exported static keys.
        "AWS_BEARER_TOKEN_BEDROCK",
        "ANTHROPIC_BEDROCK_REGION",
        "AWS_REGION",
        "AWS_DEFAULT_REGION",
        "AWS_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
        "AWS_CONTAINER_CREDENTIALS_FULL_URI",
        "AWS_WEB_IDENTITY_TOKEN_FILE",
        "AWS_ROLE_ARN",
        # Model-alias overrides. A CC session exports these as the CC model *selector*
        # (measured here: ANTHROPIC_DEFAULT_OPUS_MODEL='us.anthropic.claude-opus-5[1m]'),
        # which is a provider-prefixed, context-variant-suffixed string — not the plain
        # Anthropic id the alias table yields. Any test asserting on resolved alias output
        # then sees the developer's session config instead of the alias table.
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _no_installed_agy(monkeypatch):
    """Keep quota reads in tests away from the developer's signed-in agy."""
    monkeypatch.setattr("aido.quota_api._find_agy", lambda: None)


# --- TASK-0: sandbox AIDO_PROJECT_ROOT for every test ---


@pytest.fixture(autouse=True)
def _aido51_sandbox_project_root(tmp_path_factory, monkeypatch):
    """Sandbox AIDO_PROJECT_ROOT + clear GIT_* env for every test.

    Two independent hazards are mitigated here:

    1. **TASK-0 silent `.` fallback.** Tests that invoke nodes or CLI backends
       hit the silent `.` fallback in helpers like ``_project_root()`` and
       ``cwd=os.environ.get(..., ".")``, landing git/shell commands on the
       aido worktree itself — mass-staging deletions, writing stray commits,
       corrupting the index. Production code helpers now raise when unset;
       this fixture makes tests pass a valid sandbox path automatically.
    2. **Inherited ``GIT_*`` env vars from `git push` hooks.** When pytest
       runs inside a pre-push hook, git sets ``GIT_DIR``, ``GIT_WORK_TREE``,
       and ``GIT_INDEX_FILE`` in the environment. Subprocess calls in tests
       like ``subprocess.run(["git", ...], cwd=str(tmp_path))`` without an
       explicit ``env=`` kwarg inherit those vars and operate on the parent
       repo instead of the test's tmp_path — masking as test failures that
       only reproduce under ``git push`` (not direct pytest). Clearing
       ``GIT_*`` before every test keeps ``cwd=tmp_path`` working as expected.

    Belt-and-suspenders layer: tests that need specific env can override with
    their own ``monkeypatch.setenv(...)`` after this fixture runs.
    """
    import os as _os

    sandbox = tmp_path_factory.mktemp("aido_sandbox")
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(sandbox))
    # Strip any GIT_* env vars inherited from parent process (e.g. git push
    # pre-push hook) so git subprocesses in tests respect cwd=tmp_path.
    for _var in [k for k in _os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(_var, raising=False)
    yield sandbox


@pytest.fixture
def ai_harness_anchor(_aido51_sandbox_project_root, monkeypatch):
    """Configure a minimal explicit canonical anchor for isolated Git-repo tests."""
    anchor = _aido51_sandbox_project_root / "ai-harness"
    manifest = anchor / "docs" / "shared-canonical-manifest.txt"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("# shared-canonical-manifest.txt\n", encoding="utf-8")
    research_stub = Path(__file__).parent.parent / "src/aido/_bundled_docs/research/STUB.md.jinja"
    if not research_stub.is_file():
        research_stub = (
            Path(__file__).parent.parent / "src/aido/_public_docs/research/STUB.md.jinja"
        )
    (anchor / "docs" / "research").mkdir(parents=True)
    (anchor / "docs" / "research" / "STUB.md.jinja").write_text(
        research_stub.read_text(encoding="utf-8"), encoding="utf-8"
    )
    # Give this fixture its own projects root.  Writing under the shared pytest
    # base would leak the explicit anchor into unrelated later tests.
    project_root = _aido51_sandbox_project_root / "consumer"
    project_root.mkdir()
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(project_root))
    config = _aido51_sandbox_project_root / ".aido" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(
        f"ai_harness_source:\n  mode: working-tree\n  path: {anchor}\n",
        encoding="utf-8",
    )
    return anchor


# --- Path constants ---

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_ORCHESTRATOR_DIR = os.path.dirname(_TESTS_DIR)
_FIXTURES_DIR = os.path.join(_TESTS_DIR, "fixtures")
_CONFIGS_DIR = os.path.join(_ORCHESTRATOR_DIR, "configs")
_TEST_CONFIG_PATH = os.path.join(_FIXTURES_DIR, "test_config.yaml")


@pytest.fixture(scope="session")
def config_dir():
    """Path to the real configs/ directory."""
    return _CONFIGS_DIR


@pytest.fixture(scope="session")
def preset_dir():
    """Path to the packaged research presets in the checkout."""
    return Path(_CONFIGS_DIR).parent / "src" / "aido" / "configs"


@pytest.fixture(scope="session")
def test_config_path():
    """Path to the test fixture config YAML."""
    return _TEST_CONFIG_PATH


@pytest.fixture
def test_config():
    """A fresh ResearchConfig loaded from the test fixture YAML.

    Returns a new copy each invocation to prevent cross-test mutation.
    """
    from aido.research_config import load_research_config

    return load_research_config(_TEST_CONFIG_PATH)


@pytest.fixture(autouse=True)
def _reset_quota_tracker():
    """Reset global CLI quota tracker and capacity cooldowns before each test.

    Without this, circuit breaker / cooldown state from previous tests leaks
    through the global singleton, causing invoke_with_fallback to skip all models.
    """
    if not _AIDO_RUNTIME_DEPS_INSTALLED:
        yield
        return

    from aido.quota_tracker import cli_quota_tracker
    from aido.research_config import reset_capacity_cooldown

    cli_quota_tracker.reset()
    reset_capacity_cooldown()
    yield
    cli_quota_tracker.reset()
    reset_capacity_cooldown()


@pytest.fixture(autouse=True)
def _reset_checkpointer():
    """Force in-memory checkpointer for each test.

    Clears graphs._checkpointer_instance before each test so _get_checkpointer()
    re-evaluates the path with the current AIDO_HOME (set by _aido_home_isolation).
    Without this, a singleton opened against ~/.aido/checkpoints.db on first import
    would persist across all tests and block on the 2+ GB real DB.
    """
    if not _AIDO_RUNTIME_DEPS_INSTALLED:
        yield
        return

    import aido.graphs as _graphs

    _graphs._checkpointer_instance = None
    yield
    _graphs._checkpointer_instance = None


@pytest.fixture(autouse=True)
def _reset_reflection_engine():
    """Reset the shared DB engine + store reflection cache before each test.

    ``reflection_db.reset_connection()`` disposes the shared ``db_engine`` singleton,
    so each test's ``get_engine()`` rebuilds against the current AIDO_HOME (a fresh,
    schema-initialized SQLite DB) instead of leaking a prior test's engine. The
    ``store_backend`` reflection cache is keyed on ``id(engine)``; clear it too so a
    new engine never picks up a stale reflected Table (and the cache can't grow
    unboundedly across the session or hit id-reuse after GC).
    """
    if not _AIDO_RUNTIME_DEPS_INSTALLED:
        yield
        return

    from aido.reflection_db import reset_connection

    reset_connection()
    import aido.store_backend as _store_backend

    _store_backend._reflect_cache.clear()
    yield
    reset_connection()
    _store_backend._reflect_cache.clear()


@pytest.fixture
def mcp_search_url(monkeypatch):
    """Configure a synthetic MCP endpoint for a test that mocks the transport."""
    url = "https://search.example.invalid/mcp"
    monkeypatch.setenv("AIDO_MCP_SEARCH_URL", url)
    return url


@pytest.fixture(autouse=True)
def _block_live_mcp_search(request, monkeypatch):
    """Keep operator-provided MCP endpoints out of regular tests."""
    if request.node.get_closest_marker("live_mcp_search") or not _AIDO_RUNTIME_DEPS_INSTALLED:
        return

    monkeypatch.delenv("AIDO_MCP_SEARCH_URL", raising=False)
    import aido.mcp_web_search as mcp

    real_request = mcp._request

    def _guarded(url, *args, **kwargs):
        if url == os.environ.get("AIDO_MCP_SEARCH_URL"):
            raise AssertionError("Mock the MCP transport or mark the test live_mcp_search.")
        return real_request(url, *args, **kwargs)

    monkeypatch.setattr(mcp, "_request", _guarded)


def _is_claude_cli_command(args: object) -> bool:
    if isinstance(args, (list, tuple)):
        if not args:
            return False
        head = str(args[0])
    elif isinstance(args, str):
        stripped = args.strip()
        if not stripped:
            return False
        head = stripped.split()[0]
    else:
        return False
    return Path(head).name in {"claude", "claude.exe"}


@pytest.fixture(autouse=True)
def _block_live_claude_cli(request, monkeypatch):
    """Fail loudly if a test attempts to spawn the live claude CLI."""
    if request.node.get_closest_marker("live_claude_cli"):
        return

    real_run = subprocess.run
    real_popen = subprocess.Popen

    def _guarded_run(args, *a, **kw):
        if _is_claude_cli_command(args):
            raise AssertionError(
                f"Test attempted to spawn live claude CLI ({args!r}). "
                "Patch the CLI or backend seam, or mark the test 'live_claude_cli'."
            )
        return real_run(args, *a, **kw)

    class _GuardedPopen(real_popen):
        def __init__(self, args, *a, **kw):
            if _is_claude_cli_command(args):
                raise AssertionError(
                    f"Test attempted to spawn live claude CLI ({args!r}). "
                    "Patch the CLI or backend seam, or mark the test 'live_claude_cli'."
                )
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "run", _guarded_run)
    monkeypatch.setattr(subprocess, "Popen", _GuardedPopen)


@pytest.fixture(autouse=True)
def _isolate_cc_usage_telemetry(monkeypatch):
    """Disable CC-usage telemetry ingestion by default in tests.

    ``push_cc_events_async`` (called from ``commit_report_node``) scans the REAL
    ``~/.claude/projects/*.jsonl`` transcript corpus and POSTs to platform integration. It
    early-returns when ``AIDO_PLATFORM_API_URL`` / ``AIDO_PLATFORM_API_KEY`` are unset — which
    is the case in CI, so CI is green. But a dev shell (direnv/Doppler) leaks those
    into pytest, so any test that commits a report would scan the developer's entire
    transcript history (hundreds of MB on a heavy machine) and blow the pytest
    timeout. Unsetting the two vars restores the CI-equivalent early-return.

    Tests that exercise the telemetry itself (``test_cc_usage.py``) set these vars
    explicitly via ``patch.dict`` and patch ``_PROJECTS_DIR`` to a tmp dir, so they
    are unaffected. Mirrors the existing "isolate from the real heavy resource"
    fixtures above (checkpointer 2 GB DB, reflection engine).
    """
    if _AIDO_RUNTIME_DEPS_INSTALLED:
        from aido.optional_deps import platform_env_name

        for suffix in ("API_URL", "API_KEY"):
            monkeypatch.delenv(platform_env_name(suffix), raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_API_URL", raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_API_KEY", raising=False)


@pytest.fixture
def make_cli_response():
    """Factory fixture for building CLIResponse objects with defaults."""
    from aido.cli_backends import CLIResponse

    def _make(
        content="This is a test response with enough content to pass min length checks.",
        model="test-model",
        backend="test-backend",
        success=True,
        error=None,
        usage=None,
        duration_ms=1000,
        cost_usd=None,
    ):
        return CLIResponse(
            content=content,
            model=model,
            backend=backend,
            success=success,
            error=error,
            usage=usage,
            duration_ms=duration_ms,
            cost_usd=cost_usd,
        )

    return _make


@pytest.fixture
def successful_claude_response(make_cli_response):
    """A successful Claude CLI response with realistic content."""
    return make_cli_response(
        content="Here is a detailed research report covering all the key topics.",
        model="sonnet",
        backend="claude-code",
        usage={"input_tokens": 500, "output_tokens": 200},
    )


@pytest.fixture
def successful_gemini_response(make_cli_response):
    """A successful Gemini CLI response with realistic content."""
    return make_cli_response(
        content="Comprehensive web search results with multiple sources and findings.",
        model="gemini-2.5-flash",
        backend="gemini-cli",
        usage={"input_tokens": 2000, "output_tokens": 400},
    )


@pytest.fixture
def failed_response(make_cli_response):
    """A failed CLI response."""
    return make_cli_response(
        content="",
        success=False,
        error="timed out (30s)",
    )


@pytest.fixture
def test_research_state(test_config):
    """Minimal ResearchState dict for testing node functions."""
    return {
        "research_prompt": "best practices for testing LangGraph applications",
        "jira_key": "",
        "jira_description": "",
        "epic_description": "",
        "jira_success": False,
        "claude_findings": "",
        "gemini_findings": "",
        "merged_report": "",
        "report_content": "",
        "report_path": "",
        "claude_search_prompt": "",
        "max_loops": 1,
        "current_loop": 1,
        "merged_search_prompt": "",
        "loop_history": "",
        "research_config": test_config.to_dict(),
        "run_stats": {},
        "test_mode": False,
        "messages": [],
    }


@pytest.fixture
def tmp_report(tmp_path):
    """A temporary report file path that nodes can write to."""
    report = tmp_path / "test_report.md"
    report.write_text("# Existing Report\n\nSome baseline content here.\n")
    return str(report)


def make_claude_json(content="test response", usage=None, cost=None):
    """Build a Claude CLI JSON stdout string."""
    data = {"result": content, "subtype": "result"}
    if usage:
        data["usage"] = usage
    if cost is not None:
        data["total_cost_usd"] = cost
    return json.dumps(data)


def make_gemini_json(content="test response"):
    """Build a Gemini CLI JSON stdout string."""
    return json.dumps({"response": content})


@pytest.fixture(autouse=True)
def _make_tmp_path_deletable(tmp_path: Path):
    """Clear read-only bits under ``tmp_path`` so pytest can actually delete it.

    Tests here build real git repos in ``tmp_path``. Git writes loose objects
    mode 0444, and on Windows ``shutil.rmtree`` cannot unlink a read-only file
    (``DeleteFile`` returns ACCESS_DENIED). pytest's tmp_path cleanup passes no
    ``onexc`` handler, so the failure is swallowed and the directory survives as
    a live git repo named after the test function -- which any editor that adopts
    nearby repositories then lists as a project.

    Eighty such repositories accumulated on one Windows workstation before the
    mechanism was traced.

    Deliberately unconditional rather than a ``sys.platform`` branch -- POSIX
    ``rmtree`` only needs write on the parent directory, so this is a no-op cost
    on Linux and macOS instead of a platform special case.
    """
    yield
    if not tmp_path.exists():
        return
    for path in tmp_path.rglob("*"):
        try:
            if path.is_file() or path.is_dir():
                path.chmod(0o700)
        except OSError:
            continue


@pytest.fixture
def configured_machine_profiles(monkeypatch):
    """Explicit test billing policy, independent of the executing machine's config."""
    from aido.aido_config import DEFAULTS, METERED_PROFILE

    profiles = {
        "personal-cli": [
            "subscription-1.example.test",
            "host-a",
            "linux",
            "subscription-4.example.test",
            "subscription-5.example.test",
        ],
        METERED_PROFILE: [
            "metered-1.example.test",
            "metered-2.example.test",
            "metered-3.example.test",
            "metered-4.example.test",
            "metered-5.example.test",
        ],
    }
    monkeypatch.setitem(DEFAULTS, "machine_profiles", profiles)
    return profiles
