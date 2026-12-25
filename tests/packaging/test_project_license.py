import tomllib
from pathlib import Path


def test_project_license_matches_apache_license_and_includes_notice():
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    license_header = (root / "LICENSE").read_text(encoding="utf-8").strip().splitlines()

    assert license_header[0] == "Apache License"
    assert license_header[1].strip() == "Version 2.0, January 2004"
    assert project["license"] == "Apache-2.0"
    assert {"LICENSE", "NOTICE"} <= set(project["license-files"])
    assert "Copyright 2026 aido contributors" in (root / "NOTICE").read_text(encoding="utf-8")
