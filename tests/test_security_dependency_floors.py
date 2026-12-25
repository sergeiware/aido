"""Verify uv.lock satisfies every security floor declared in [tool.uv].constraint-dependencies."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SECURITY_FLOORS: dict[str, str] = {
    "certifi": "2026.10.18",
    "filelock": "4.2.1",
    "langgraph": "1.2.14",
    "langgraph-checkpoint-postgres": "3.1.3",
    "langgraph-checkpoint-sqlite": "3.1.2",
    "langgraph-sdk": "0.4.6",
    "mako": "1.4.2",
    "mcp": "1.30.0",
    "pillow": "13.0.0",
    "pyasn1": "0.6.5",
    "pyjwt": "2.15.0",
    "setuptools": "84.1.0",
    "soupsieve": "4.0.0",
    "starlette": "1.0.1",
    "urllib3": "2.8.0",
    "virtualenv": "21.14.9",
}


def _locked_versions(lock_path: Path) -> dict[str, list[Version]]:
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    versions: dict[str, list[Version]] = {}
    for pkg in data.get("package", []):
        name = str(pkg.get("name", "")).lower().replace("_", "-")
        raw_version = pkg.get("version")
        if name and raw_version:
            versions.setdefault(name, []).append(Version(str(raw_version)))
    return versions


def test_pyproject_declares_all_expected_security_floors() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    constraints = pyproject.get("tool", {}).get("uv", {}).get("constraint-dependencies", [])
    by_name = {
        Requirement(entry).name.lower().replace("_", "-"): Requirement(entry)
        for entry in constraints
    }
    for pkg, min_version in EXPECTED_SECURITY_FLOORS.items():
        assert pkg in by_name, (
            f"missing security floor for {pkg} in [tool.uv].constraint-dependencies"
        )
        assert Version(min_version) in by_name[pkg].specifier, (
            f"security floor {by_name[pkg]} does not include {min_version}"
        )


def test_uv_lock_satisfies_every_declared_security_floor() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    constraints = pyproject.get("tool", {}).get("uv", {}).get("constraint-dependencies", [])
    locked = _locked_versions(REPO_ROOT / "uv.lock")

    violations: list[str] = []
    for entry in constraints:
        req = Requirement(entry)
        name = req.name.lower().replace("_", "-")
        for version in locked.get(name, []):
            if version not in req.specifier:
                violations.append(f"{name}=={version} violates {entry}")

    assert not violations, "uv.lock violates security floors: " + "; ".join(violations)
