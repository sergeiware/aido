from pathlib import Path

WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "ci.yml"


def test_dependency_audit_runs_after_coverage_tests_and_before_upload() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")

    test_step = workflow.index("- name: Test with coverage")
    audit_step = workflow.index("- name: Dependency vulnerability audit (OSV)")
    upload_step = workflow.index("- name: Upload coverage to Codecov")

    assert test_step < audit_step < upload_step
