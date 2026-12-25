"""Public development dependencies must remain independent of fleet tooling."""

import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from scripts.check_workflow_runner_safety import hosted_runner

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.y*ml"))


def test_lock_uses_only_the_public_package_index():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    for package in lock["package"]:
        if package["name"] == "aido":
            assert package["source"] == {"editable": "."}
        else:
            assert package["source"] == {"registry": "https://pypi.org/simple"}, package["name"]


def test_default_sync_installs_the_public_dev_group():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert project["tool"]["uv"].get("default-groups", ["dev"]) == ["dev"]
    assert not project["tool"]["uv"].get("sources")
    assert "dev" in project["dependency-groups"]
    assert "fleet" not in project["dependency-groups"]


def test_ruff_config_is_self_contained():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    ruff = project["tool"]["ruff"]

    assert "extend" not in ruff
    assert ruff["lint"]["select"]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_jobs_use_hosted_runners(path):
    workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
    for name, job in workflow["jobs"].items():
        assert hosted_runner(job["runs-on"]), name


@pytest.mark.parametrize(
    "path",
    [path for path in WORKFLOWS if path.name != "canonical-sync.yml"],
    ids=lambda path: path.name,
)
def test_public_workflows_do_not_reference_deploy_keys(path):
    assert not re.search(r"\b[A-Z_]*DEPLOY_KEY\b", path.read_text())


@pytest.mark.parametrize("configured", [False, True], ids=["default", "opt-in"])
def test_direnv_loads_explicit_environment_and_defaults_tracing_off(tmp_path, configured):
    direnv = shutil.which("direnv")
    if direnv is None:
        pytest.skip("direnv is not installed")
    if not (ROOT / ".envrc").is_file():
        pytest.skip(".envrc is not included in the public distribution")

    (tmp_path / ".envrc").write_text((ROOT / ".envrc").read_text())
    if configured:
        (tmp_path / ".env").write_text(
            "DOPPLER_PROJECT=example-project\nDOPPLER_CONFIG=example-config\nLANGSMITH_TRACING=true\n"
        )
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
    subprocess.run([direnv, "allow", "."], cwd=tmp_path, env=env, capture_output=True, check=True)
    expected = ("true", "example-project", "example-config") if configured else ("false", "", "")
    subprocess.run(
        [
            direnv,
            "exec",
            ".",
            sys.executable,
            "-c",
            (
                "import os, sys; "
                "keys = ('LANGSMITH_TRACING', 'DOPPLER_PROJECT', 'DOPPLER_CONFIG'); "
                "assert tuple(os.getenv(key, '') for key in keys) == tuple(sys.argv[1:])"
            ),
            *expected,
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=True,
    )


@pytest.mark.parametrize("fails", [False, True], ids=["pass", "fail"])
@pytest.mark.parametrize("retention", ["none", "failed"])
def test_pytest_without_fleet_plugins_has_safe_temp_root_and_known_ini(tmp_path, fails, retention):
    # Exercise the real conftest hook, including when autoload is disabled.
    project = tmp_path / "project"
    project.mkdir()
    tests = project / "tests"
    tests.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sibling = scratch / "unrelated"
    sibling.mkdir()
    (tests / "conftest.py").write_text((ROOT / "tests/conftest.py").read_text())
    (project / "pytest.ini").write_text(
        f"[pytest]\ntestkit_enabled = false\ntmp_path_retention_policy = {retention}\n"
    )
    (tests / "test_probe.py").write_text(
        "from pathlib import Path\n"
        "def test_scratch(tmp_path, pytestconfig):\n"
        "    assert not pytestconfig.getini('testkit_enabled')\n"
        "    base = Path(pytestconfig.option.basetemp)\n"
        "    assert base.parent.name.startswith('aido-pytest-')\n"
        "    assert base in tmp_path.parents\n"
        f"    Path({str(tmp_path / 'wrapper.txt')!r}).write_text(str(base.parent))\n"
        f"    assert not {fails!r}\n"
    )
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(scratch)
    # The fallback ini registration should also work with fleet installed but disabled.
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--strict-config", "-q", str(project)],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == int(fails), result.stdout + result.stderr
    wrapper = Path((tmp_path / "wrapper.txt").read_text())
    assert wrapper.parent == scratch
    assert wrapper.exists() is (fails and retention == "failed")
    assert sibling.is_dir()
