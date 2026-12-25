"""TASK-0 -- ``[tool.uv] required-version`` must be a floor, never strict equality.

An exact ``==`` pin makes every newer uv refuse before creating a venv, which blocks
provisioning and every pre-push test gate on hosts running a newer machine-wide uv.
This guard asserts the operator so bumping the floor stays valid while re-pinning to
strict equality fails loudly.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"


def _required_version(pyproject: Path = PYPROJECT) -> str:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return str(data["tool"]["uv"]["required-version"]).strip()


def _assert_floor_constraint(constraint: str) -> None:
    assert constraint, "pyproject declares no [tool.uv] required-version"
    assert not constraint.startswith("=="), (
        f"[tool.uv] required-version is {constraint!r} -- strict equality makes this repo "
        "unprovisionable on any machine whose uv differs. Use a '>=' floor instead."
    )
    assert constraint.startswith(">="), (
        f"[tool.uv] required-version is {constraint!r}; expected a '>=' floor."
    )


def test_given_pyproject_when_read_then_it_declares_a_uv_required_version() -> None:
    assert _required_version(), "pyproject declares no [tool.uv] required-version"


def test_given_a_newer_uv_when_the_constraint_is_a_floor_then_it_is_not_strict_equality() -> None:
    _assert_floor_constraint(_required_version())


def test_given_strict_equality_pin_when_validated_then_the_guard_rejects_it(
    tmp_path: Path,
) -> None:
    pinned = tmp_path / "pyproject.toml"
    pinned.write_text('[tool.uv]\nrequired-version = "==0.12.5"\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="strict equality"):
        _assert_floor_constraint(_required_version(pinned))
