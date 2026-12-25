import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT = REPO_ROOT / "pyproject.toml"

_JOBS_INSTALLING_UV = 2


def _required_uv_version() -> str:
    """The version `[tool.uv] required-version` pins, without its comparator."""
    required = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["uv"][
        "required-version"
    ]
    return required.lstrip(">=<~!^ ")


def test_ci_workflow_pins_the_uv_installer_to_the_version_pyproject_requires() -> None:
    """Both jobs must install exactly the uv that this checkout requires.

    The version is read from pyproject rather than restated here: the pin and
    the requirement drifting apart is the failure this guards (TASK-0 — an
    unversioned installer fetches latest, which can run ahead of
    required-version and make every uv call in the checkout refuse instantly).

    This asserted `astral-sh/setup-uv@v4` until that action was deliberately
    abandoned: it hangs through the fleet's intercepting proxy, so
    both jobs now use the plain curl installer. The test kept pinning the
    mechanism rather than the property and went red on trunk without anything
    being wrong.
    """
    workflow = CI_WORKFLOW.read_text(encoding="utf-8")
    pinned_installer = f"https://astral.sh/uv/{_required_uv_version()}/install.sh"

    assert workflow.count(pinned_installer) == _JOBS_INSTALLING_UV
    # Matched on a `uses:` step, not on the substring: the workflow *explains*
    # why it abandoned setup-uv, so a bare `"astral-sh/setup-uv" not in` hits
    # that comment and fails on prose.
    assert not re.search(r"^\s*uses:\s*astral-sh/setup-uv", workflow, re.MULTILINE)


def test_ci_workflow_is_manual_only() -> None:
    workflow = CI_WORKFLOW.read_text()

    assert re.search(r"^on:\n  workflow_dispatch:\s*$", workflow, re.MULTILINE)
    assert not re.search(r"^  (?:push|pull_request):", workflow, re.MULTILINE)


def test_given_ci_when_read_then_python_is_pinned_per_job_and_sdists_refused():
    workflow = CI_WORKFLOW.read_text()

    assert workflow.count('UV_PYTHON: "3.11"') == _JOBS_INSTALLING_UV
    assert "uv sync --locked" in workflow
    assert "--no-build-package numpy --no-build-package regex" in workflow
