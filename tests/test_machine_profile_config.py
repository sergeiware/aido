"""Profile policy is runtime configuration; source must remain host agnostic."""

from __future__ import annotations

import ast
from hashlib import sha256
from pathlib import Path

import pytest

from aido import route_labels
from aido.aido_config import DEFAULTS, METERED_PROFILE, AidoConfigError
from aido.machine_profile import canonical_host, detect_profile, resolve_profile


@pytest.fixture
def config_layout(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    repo = projects / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    monkeypatch.setenv("AIDO_MACHINE_ID", "host-a")
    return projects / ".aido/config.yaml", repo / ".aido/config.yaml"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("host", "expected"),
    [("host-a", "personal-cli"), ("host-b", METERED_PROFILE), ("host-c", "unknown")],
)
def test_detect_profile_uses_configured_policy(config_layout, monkeypatch, host, expected):
    projects_config, _ = config_layout
    _write(
        projects_config, "machine_profiles:\n  subscription: [host-a]\n  metered-api: [host-b]\n"
    )
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    assert detect_profile() == expected


def test_aliased_host_id_when_detecting_profile_then_resolves_through_config_alias(
    config_layout, monkeypatch, capsys
):
    projects_config, _ = config_layout
    _write(
        projects_config,
        "machine_host_aliases:\n  previous-worker.example.test: api-worker.example.test\n"
        "machine_profiles:\n  metered-api: [api-worker.example.test]\n",
    )
    monkeypatch.setenv("AIDO_MACHINE_ID", "previous-worker.example.test")
    assert detect_profile() == METERED_PROFILE
    assert canonical_host("previous-worker.example.test") == "api-worker.example.test"
    assert (
        "AIDO_MACHINE_ID=previous-worker.example.test was renamed to api-worker.example.test"
        in capsys.readouterr().err
    )


def test_explicit_metered_profile_uses_neutral_name(config_layout, monkeypatch, tmp_path):
    projects_config, _ = config_layout
    _write(projects_config, "machine_profiles:\n  metered-api: [host-a]\n")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    assert resolve_profile("metered-api", "quick") == METERED_PROFILE


def test_legacy_metered_profile_key_is_normalized_on_config_load(config_layout, monkeypatch):
    projects_config, _ = config_layout
    legacy_label = "example-legacy-profile"
    monkeypatch.setitem(
        route_labels._LEGACY_ROUTE_FINGERPRINTS,
        sha256(legacy_label.encode()).hexdigest(),
        METERED_PROFILE,
    )
    _write(projects_config, f"machine_profiles:\n  {legacy_label}: [host-a]\n")
    assert detect_profile() == METERED_PROFILE


def test_detect_profile_has_no_implicit_hosts_and_unknown_still_gates(config_layout):
    assert DEFAULTS["machine_profiles"] == {}
    assert detect_profile() == "unknown"
    with pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")


def test_detect_profile_repo_policy_replaces_projects_policy(config_layout, monkeypatch):
    projects_config, repo_config = config_layout
    _write(projects_config, "machine_profiles:\n  subscription: [host-a, host-b]\n")
    _write(repo_config, "machine_profiles:\n  metered-api: [host-a]\n")
    assert detect_profile() == METERED_PROFILE
    monkeypatch.setenv("AIDO_MACHINE_ID", "host-b")
    assert detect_profile() == "unknown"
    _write(repo_config, "machine_profiles: {}\n")
    monkeypatch.setenv("AIDO_MACHINE_ID", "host-a")
    assert detect_profile() == "unknown"


@pytest.mark.parametrize("level", [0, 1])
def test_detect_profile_reads_changes_between_calls(config_layout, level):
    config = config_layout[level]
    _write(config, "machine_profiles:\n  subscription: [host-a]\n")
    assert detect_profile() == "personal-cli"
    _write(config, "machine_profiles:\n  metered-api: [host-a]\n")
    assert detect_profile() == METERED_PROFILE


@pytest.mark.parametrize(
    "policy",
    [
        "null",
        "[]",
        "{other: [host-a]}",
        "{subscription: host-a}",
        "{subscription: [123]}",
        "{subscription: ['']}",
    ],
)
def test_detect_profile_rejects_invalid_policy(config_layout, policy):
    _, config = config_layout
    _write(config, f"machine_profiles: {policy}\n")
    with pytest.raises(AidoConfigError, match="machine_profiles"):
        detect_profile()


def test_source_has_no_machine_specific_string_constants():
    forbidden = (
        "/home/" + Path.home().name + "/",
        "/Users/" + Path.home().name + "/",
    )
    source = Path(__file__).resolve().parents[1] / "src/aido"
    paths = sorted(source.rglob("*.py"))
    assert paths, "source scan must cover Python files"
    violations = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and ast.get_docstring(node) is not None
            ):
                docstrings.add(node.body[0].value)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node not in docstrings
                and any(value in node.value.lower() for value in forbidden)
            ):
                violations.append(f"{path.relative_to(source)}:{node.lineno}")
    assert not violations, "Machine-specific source strings at " + ", ".join(violations)
