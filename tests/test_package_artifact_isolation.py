"""T-05R release-artifact checks against real wheel and sdist builds."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

import pytest
import yaml

from aido.canonical_resources import _ALLOWLIST
from aido.canonical_vendor import _RESOURCES

_REPO_ROOT = Path(__file__).parents[1]
_BUNDLE_ROOT = _REPO_ROOT / "src" / "aido" / "_bundled_docs"
_BUNDLE_METADATA = {"__init__.py", "canonical-vendor-lock.json", "vendor-manifest.yaml"}
_EDITOR_STATIC = _REPO_ROOT / "src" / "aido" / "editor" / "static"


def _command_env(*, uv_cache: Path | None = None) -> dict[str, str]:
    """Return a subprocess environment that cannot resolve this source checkout."""
    env = os.environ.copy()
    env.pop("AIDO_PROJECT_ROOT", None)
    env.pop("PYTHONPATH", None)
    # On Linux, glibc reserves arenas per build-tool thread. Cap that virtual
    # address space so uv builds fit under pytest's inherited 2 GiB RLIMIT_AS.
    env["MALLOC_ARENA_MAX"] = "2"
    if uv_cache is not None:
        env["UV_CACHE_DIR"] = str(uv_cache)
    return env


def test_artifact_commands_bound_allocator_arenas(monkeypatch):
    monkeypatch.setenv("MALLOC_ARENA_MAX", "64")

    assert _command_env()["MALLOC_ARENA_MAX"] == "2"


def _run(command: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _expected_bundle_members() -> set[str]:
    manifest = yaml.safe_load((_BUNDLE_ROOT / "vendor-manifest.yaml").read_text(encoding="utf-8"))
    destinations = {record["source_path"] for record in manifest["records"]}
    lock = json.loads((_BUNDLE_ROOT / "canonical-vendor-lock.json").read_text(encoding="utf-8"))
    destinations.update(record["destination_path"] for record in lock["resources"])
    expected = destinations | _BUNDLE_METADATA
    source_files = {
        path.relative_to(_BUNDLE_ROOT).as_posix()
        for path in _BUNDLE_ROOT.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert source_files == expected, (
        "source bundled resource tree differs from the packaged vendor manifest: "
        f"unmapped_source={sorted(source_files - expected)}, "
        f"missing_source={sorted(expected - source_files)}"
    )
    return expected


def test_every_packaged_runtime_allowlist_resource_is_lock_governed():
    """No package fallback may bypass authoritative vendor provenance."""
    lock = json.loads((_BUNDLE_ROOT / "canonical-vendor-lock.json").read_text(encoding="utf-8"))
    locked = {record["destination_path"] for record in lock["resources"]}

    assert locked >= _ALLOWLIST
    assert locked == {resource.destination_path for resource in _RESOURCES}


def _wheel_bundle_members(wheel: Path) -> dict[str, bytes]:
    prefix = "aido/_bundled_docs/"
    with zipfile.ZipFile(wheel) as archive:
        return {
            name.removeprefix(prefix): archive.read(name)
            for name in archive.namelist()
            if name.startswith(prefix) and not name.endswith("/")
        }


def _sdist_bundle_members(sdist: Path) -> dict[str, bytes]:
    marker = "/src/aido/_bundled_docs/"
    with tarfile.open(sdist) as archive:
        return {
            member.name.split(marker, 1)[1]: extracted.read()
            for member in archive.getmembers()
            if member.isfile()
            and marker in member.name
            and (extracted := archive.extractfile(member)) is not None
        }


def _assert_bundle_matches_manifest(*, artifact: Path, members: dict[str, bytes]) -> None:
    expected = _expected_bundle_members()
    assert set(members) == expected, (
        f"{artifact.name} bundled resources differ from the packaged vendor manifest: "
        f"missing={sorted(expected - set(members))}, extra={sorted(set(members) - expected)}"
    )
    for relpath in expected:
        assert members[relpath] == (_BUNDLE_ROOT / relpath).read_bytes(), (
            f"{artifact.name} corrupts bundled resource {relpath}"
        )

    lock = json.loads(members["canonical-vendor-lock.json"])
    for record in lock["resources"]:
        assert hashlib.sha256(members[record["destination_path"]]).hexdigest() == record["sha256"]


def _venv_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _probe_installed_artifact(artifact: Path, *, workdir: Path, uv_cache: Path) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    environment = workdir / artifact.stem
    # `uv venv` (not stdlib venv.EnvBuilder): the stdlib venv module's
    # ensurepip bootstrap and its symlink-based launcher both crash against
    # this host's python-build-standalone CPython 3.14 (ensurepip aborts with
    # SIGABRT; a plain symlinked venv python fails to locate libpython3.14
    # via dyld) — a toolchain issue orthogonal to this package. `uv venv` +
    # `uv pip install --no-deps` correctly handles this interpreter's layout.
    create = _run(["uv", "venv", str(environment)], cwd=workdir, env=_command_env())
    assert create.returncode == 0, create.stderr
    python = _venv_python(environment)
    # Same scratch `UV_CACHE_DIR` the build ran under, deliberately. `--offline`
    # serves only one of this gate's assertions — that the artifact's own *runtime*
    # needs nothing off the network — but installing the SDIST still runs the
    # isolated build backend, and `build-system.requires` (setuptools) is a registry
    # package that must therefore be readable from cache. Left on the default cache,
    # this passed or failed on whether the developer's ambient uv cache happened to
    # hold setuptools: green on the machine it was written on, "network was disabled"
    # on a fresh one. The build populates the scratch cache first, so pointing both at
    # it makes the offline constraint test the artifact instead of the host.
    install = _run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            "--offline",
            str(artifact),
        ],
        cwd=workdir,
        env=_command_env(uv_cache=uv_cache),
    )
    assert install.returncode == 0, install.stderr

    probe = _run(
        [
            str(python),
            "-c",
            (
                "from importlib import resources; "
                "import aido.canonical_resources; "
                "root = resources.files('aido._bundled_docs'); "
                "assert root.joinpath('canonical-vendor-lock.json').is_file(); "
                "assert root.joinpath('analysis/STUB.md.jinja').read_bytes(); "
                "assert root.joinpath('procedures/task-authoring-standards.md').read_text("
                "encoding='utf-8')"
            ),
        ],
        cwd=workdir,
        env=_command_env(),
    )
    assert probe.returncode == 0, probe.stderr


def _assert_build_succeeded(build: subprocess.CompletedProcess[str]) -> None:
    """Fail hard on any build error — including an isolated-build-backend fetch
    failure. This is the authoritative release gate (T-05R): it must never
    silently pass without actually building, inspecting, and probing both
    artifacts, so a build failure is always a hard failure here, never a
    skip (N-2)."""
    assert build.returncode == 0, build.stderr


def test_isolated_build_backend_fetch_failure_fails_hard_not_skip():
    """N-2 regression: a uv-build fetch failure must fail this release gate, never skip it."""
    fake_build = subprocess.CompletedProcess(
        args=["uv", "build"],
        returncode=1,
        stdout="",
        stderr="error: Failed to fetch: `setuptools>=68.0` could not be resolved",
    )
    with pytest.raises(AssertionError, match="Failed to fetch"):
        _assert_build_succeeded(fake_build)


def test_built_artifacts_include_exact_bundled_resources_and_work_without_dependencies(tmp_path):
    """Build, inspect, and directly probe both distributable package artifacts."""
    assert shutil.which("uv") is not None, "uv is required to verify release artifacts"

    output_dir = tmp_path / "dist"
    uv_cache = tmp_path / "uv-cache"
    build = _run(
        ["uv", "build", "--out-dir", str(output_dir)],
        cwd=_REPO_ROOT,
        env=_command_env(uv_cache=uv_cache),
    )
    _assert_build_succeeded(build)

    wheels = list(output_dir.glob("*.whl"))
    sdists = list(output_dir.glob("*.tar.gz"))
    assert len(wheels) == 1, output_dir.iterdir()
    assert len(sdists) == 1, output_dir.iterdir()

    artifacts = (
        (wheels[0], _wheel_bundle_members(wheels[0])),
        (sdists[0], _sdist_bundle_members(sdists[0])),
    )
    for artifact, members in artifacts:
        _assert_bundle_matches_manifest(artifact=artifact, members=members)
        _probe_installed_artifact(artifact, workdir=tmp_path / artifact.stem, uv_cache=uv_cache)


def test_installed_wheel_cli_migrates_without_repository_config(tmp_path):
    """A public install must execute migrations, not silently skip missing alembic.ini."""
    output_dir = tmp_path / "dist"
    build = _run(
        ["uv", "build", "--wheel", "--out-dir", str(output_dir)],
        cwd=_REPO_ROOT,
        env=_command_env(),
    )
    _assert_build_succeeded(build)
    (wheel,) = output_dir.glob("*.whl")
    environment = tmp_path / "venv"
    create = _run(["uv", "venv", str(environment)], cwd=tmp_path, env=_command_env())
    assert create.returncode == 0, create.stderr
    python = _venv_python(environment)
    install = _run(
        ["uv", "pip", "install", "--python", str(python), str(wheel)],
        cwd=tmp_path,
        env=_command_env(),
    )
    assert install.returncode == 0, install.stderr
    env = {
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "AIDO_HOME": str(tmp_path / ".aido"),
        "AIDO_TEST_DB_URL": f"sqlite:///{tmp_path / 'standalone.db'}",
        "LANGSMITH_TRACING": "false",
        "MALLOC_ARENA_MAX": "2",
    }
    cli = environment / ("Scripts/aido.exe" if os.name == "nt" else "bin/aido")
    for args in (("--help",), ("research", "--help"), ("doctor",), ("db", "migrate")):
        result = _run([str(cli), *args], cwd=tmp_path, env=env)
        assert result.returncode == 0, result.stdout + result.stderr
        if args == ("db", "migrate"):
            assert "Upgraded to: 0019" in result.stdout, result.stdout + result.stderr
    probe = _run(
        [
            str(python),
            "-c",
            (
                "from importlib.metadata import distribution; "
                "from importlib.util import find_spec; "
                "import sqlite3; "
                "assert all(find_spec(name) is None for name in "
                "('example_platform', 'ai_harness', 'fleet_testkit')); "
                "dist = distribution('aido'); "
                "assert dist.metadata['Description-Content-Type'] == 'text/markdown'; "
                "assert dist.metadata.get_payload().strip(); "
                "assert sqlite3.connect('standalone.db').execute("
                "'SELECT version_num FROM alembic_version').fetchone() == ('0019',)"
            ),
        ],
        cwd=tmp_path,
        env=env,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr


@pytest.fixture(scope="module")
def standalone_artifacts(tmp_path_factory):
    scratch = tmp_path_factory.mktemp("artifacts")
    build = _run(["uv", "build", "--out-dir", str(scratch)], cwd=_REPO_ROOT, env=_command_env())
    _assert_build_succeeded(build)
    return {
        kind: next(scratch.glob(pattern))
        for kind, pattern in {
            "wheel": "*.whl",
            "sdist": "*.tar.gz",
        }.items()
    }


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_installed_artifact_serves_editor_assets(kind, standalone_artifacts, tmp_path):
    cwd = tmp_path / "outside"
    cwd.mkdir()
    venv = tmp_path / "venv"
    env = _command_env()
    env.pop("AIDO_DEV", None)
    create = _run(["uv", "venv", str(venv)], cwd=cwd, env=env)
    assert create.returncode == 0, create.stderr
    python = _venv_python(venv)
    install = _run(
        ["uv", "pip", "install", "--python", str(python), str(standalone_artifacts[kind])],
        cwd=cwd,
        env=env,
    )
    assert install.returncode == 0, install.stderr

    probe = _run(
        [
            str(python),
            "-I",
            "-c",
            """
import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from aido.editor import server

assert Path(server.__file__).is_relative_to(sys.prefix)
with TestClient(server.app) as client:
    index = client.get("/")
    assert index.status_code == 200
    assets = re.findall(r'(?:src|href)="(/assets/[^" ]+)"', index.text)
    assert {Path(asset).suffix for asset in assets} >= {".css", ".js"}
    for asset in [*assets, "/favicon.svg", "/icons.svg", "/THIRD_PARTY_NOTICES.txt"]:
        response = client.get(asset)
        assert response.status_code == 200, asset
        assert response.content, asset
    assert b"react@" in response.content
    assert b"MIT License" in response.content
""",
        ],
        cwd=cwd,
        env=env,
    )
    assert probe.returncode == 0, probe.stderr


@pytest.mark.skipif(
    os.environ.get("AIDO_TEST_EDITOR_REBUILD") != "1",
    reason="set AIDO_TEST_EDITOR_REBUILD=1 to rebuild with Node and npm",
)
def test_packaged_editor_tree_matches_lockfile_rebuild(tmp_path):
    output = tmp_path / "editor"
    result = _run(
        [sys.executable, "-m", "scripts.build_editor_assets", str(output)],
        cwd=_REPO_ROOT,
        env=_command_env(),
    )
    assert result.returncode == 0, result.stdout + result.stderr

    expected = {path.relative_to(output): path for path in output.rglob("*") if path.is_file()}
    packaged = {
        path.relative_to(_EDITOR_STATIC) for path in _EDITOR_STATIC.rglob("*") if path.is_file()
    }
    assert expected.keys() == packaged
    assert all(path.suffix != ".map" for path in expected)
    for relative_path, rebuilt in expected.items():
        if rebuilt.read_bytes() != (_EDITOR_STATIC / relative_path).read_bytes():
            pytest.fail(f"Packaged editor asset differs from the rebuild: {relative_path}")


@pytest.fixture
def standalone_dsn(tmp_path_factory):
    for executable in ("initdb", "postgres", "pg_isready", "psql"):
        assert shutil.which(executable), (
            f"{executable} is required for the standalone artifact test"
        )
    root = tmp_path_factory.mktemp("pg")
    data = root / "data"
    env = {"PATH": os.defpath, "HOME": str(root)}
    init = _run(
        ["initdb", "-D", str(data), "-U", "bootstrap", "--auth=trust", "--no-locale", "-E", "UTF8"],
        cwd=root,
        env=env,
    )
    assert init.returncode == 0, init.stderr
    with subprocess.Popen(
        ["postgres", "-D", str(data), "-k", str(root), "-c", "listen_addresses="],
        cwd=root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as postgres:
        try:
            for _ in range(50):
                ready = _run(
                    ["pg_isready", "-h", str(root), "-U", "aido_test", "-d", "postgres"],
                    cwd=root,
                    env=env,
                )
                if ready.returncode == 0:
                    break
                assert postgres.poll() is None, "temporary PostgreSQL exited during startup"
                time.sleep(0.1)
            else:
                pytest.fail("temporary PostgreSQL did not start")
            create = _run(
                [
                    "psql",
                    "-X",
                    "-h",
                    str(root),
                    "-U",
                    "bootstrap",
                    "-d",
                    "postgres",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-c",
                    "CREATE ROLE aido_test LOGIN",
                    "-c",
                    "CREATE DATABASE aido_test OWNER aido_test",
                ],
                cwd=root,
                env=env,
            )
            assert create.returncode == 0, create.stderr
            yield "postgresql+psycopg://aido_test@/aido_test?" + urlencode({"host": str(root)})
        finally:
            if postgres.poll() is None:
                os.killpg(postgres.pid, signal.SIGTERM)
                try:
                    postgres.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(postgres.pid, signal.SIGKILL)
                    postgres.wait()


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("AIDO_TEST_ARTIFACTS") != "1",
    reason="set AIDO_TEST_ARTIFACTS=1 to build and install artifacts and start disposable PostgreSQL",
)
@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_installed_artifact_standalone_features(
    kind, standalone_artifacts, standalone_dsn, tmp_path
):
    venv = tmp_path / "venv"
    cwd = tmp_path / "outside"
    cwd.mkdir()
    create = _run(["uv", "venv", str(venv)], cwd=cwd, env=_command_env())
    assert create.returncode == 0, create.stderr
    python = _venv_python(venv)
    install = _run(
        ["uv", "pip", "install", "--python", str(python), str(standalone_artifacts[kind])],
        cwd=cwd,
        env=_command_env(),
    )
    assert install.returncode == 0, install.stderr
    env = {
        "PATH": os.defpath,
        "HOME": str(cwd),
        "AIDO_HOME": str(cwd / ".aido"),
        "AIDO_DB_DSN": standalone_dsn,
        "LANGSMITH_TRACING": "false",
    }
    cli = python.with_name("aido")
    migrate = _run([str(cli), "db", "migrate", "--standalone"], cwd=cwd, env=env)
    assert migrate.returncode == 0, migrate.stdout + migrate.stderr
    assert "Upgraded to: 0019" in migrate.stdout
    bootstrap = _run([str(cli), "db", "bootstrap"], cwd=cwd, env=env)
    assert bootstrap.returncode == 1
    assert (
        "requires the optional platform integration package" in bootstrap.stdout + bootstrap.stderr
    )

    probe = _run(
        [
            str(python),
            "-c",
            """
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path
from sqlalchemy import text
from aido.db_engine import get_engine
from aido.depth import DEPTH_CONFIG_MAP, DEPTH_PROFILE_CONFIG_MAP
from aido.research_config import load_research_config

assert find_spec("example_platform") is None
assert find_spec("ai_harness") is None
presets = {item.name for item in files("aido").joinpath("configs").iterdir()}
assert len(presets) == 11
advertised = set(DEPTH_CONFIG_MAP.values()) | set(DEPTH_PROFILE_CONFIG_MAP.values())
assert {Path(path).name for path in advertised} <= presets
for name in presets:
    assert load_research_config(f"configs/{name}").timeouts.total_run_s > 0
override = Path("configs/research_normal.yaml")
override.parent.mkdir()
override.write_text("mode: solo\\nmax_loops: 39\\n")
assert load_research_config(str(override)).max_loops == 39
with get_engine().begin() as conn:
    assert conn.execute(text("SELECT version_num FROM aido.alembic_version")).scalar_one() == "0019"
    assert conn.execute(text("SELECT to_regclass('aido_checkpoints.checkpoints')")).scalar_one()
    part = conn.execute(text(
        "INSERT INTO aido_obs.progress_events (run_id, ts) VALUES ('fixture', now()) "
        "RETURNING tableoid::regclass::text"
    )).scalar_one()
    assert part == "aido_obs.progress_events_default"
""",
        ],
        cwd=cwd,
        env=env,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr

    doc = cwd / "fixture.md"
    doc.write_text("# Fixture\n\n[Paper](https://arxiv.org/abs/2101.00001)\n")
    config = cwd / "offline.toml"
    config.write_text(
        "[dead_links]\nlychee = false\n[existence]\n"
        "semantic_scholar = false\nopenalex = false\ndblp = false\n"
        "[body_text]\ns2_snippet = false\nunpaywall = false\ncore = false\n"
        "arxiv_html = false\narxiv_pdf = false\n"
    )
    (cwd / "crossref.json").write_text(
        json.dumps({"message": {"items": [{"title": ["Fixture paper"]}]}})
    )
    citation = _run(
        [
            str(python),
            "-c",
            """
import json
from pathlib import Path
from unittest.mock import patch
from aido.citation_validator.cli import main

payload = json.loads(Path("crossref.json").read_text())
with (
    patch("habanero.Crossref.works", return_value=payload) as lookup,
    patch("socket.socket.connect", side_effect=AssertionError("network disabled")),
):
    main()
    lookup.assert_called_once()
""",
            "--path",
            str(doc),
            "--config",
            str(config),
            "--run-id",
            "fixture",
            "--checkpoint-every",
            "0",
            "--no-llm",
        ],
        cwd=cwd,
        env=env,
    )
    assert citation.returncode == 0, citation.stdout + citation.stderr
    report = cwd / "citation-validation" / "validation-report_fixture.json"
    (match,) = json.loads(report.read_text())["docs"][0]["citations"]
    assert (match["id"], match["crossref_title"], match["verdict"]) == (
        "2101.00001",
        "Fixture paper",
        "WARN",
    )
