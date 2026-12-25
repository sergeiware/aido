"""Keep CI's coverage plugin available with the default dev installation."""

import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_default_dev_dependencies_include_pytest_coverage_plugin() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    dependencies = {Requirement(dep).name for dep in config["dependency-groups"]["dev"]}

    assert "pytest-cov" in dependencies


def test_default_dev_dependencies_include_mutmut() -> None:
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    dependencies = {Requirement(dep).name for dep in config["dependency-groups"]["dev"]}

    assert "mutmut" in dependencies
