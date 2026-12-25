"""Hold the public snapshot to its default-deny path policy."""

import re
import tomllib

import pytest

from scripts import check_public_export as export


def test_manifest_partitions_the_tracked_tree(capsys):
    assert export.main() == 0
    stdout, stderr = capsys.readouterr()
    counts = re.fullmatch(r"include: ([1-9]\d*), exclude: ([1-9]\d*), unlisted: 0\n", stdout)
    assert counts is not None
    assert sum(map(int, counts.groups())) == len(set(export.tracked_files(export.ROOT)))
    assert stderr == ""


def test_manifest_records_the_fresh_history_and_identity_review():
    path = export.ROOT / export.MANIFEST_PATH
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    assert set(data["fresh_history_exclude"]) == {
        "Existing Git history, refs, tags, and notes",
        "Issue exports and CI artifacts",
        "Private author mappings and source-to-release mappings",
    }

    tracked = set(export.tracked_files(export.ROOT))
    manifest = export.load_manifest(path)
    assert {"README.md", "SECURITY.md", "CODE_OF_CONDUCT.md"} <= manifest.identity_scrub.keys()
    for path in manifest.identity_scrub:
        if path not in tracked or manifest.disposition(path) != "include":
            pytest.fail("An identity review entry lacks a tracked include path.", pytrace=False)


def test_manifest_text_uses_neutral_paths_and_reasons():
    text = (export.ROOT / export.MANIFEST_PATH).read_text(encoding="utf-8")
    if re.search(
        r"\b[A-Z_]*DEPLOY_KEY\b|[\w.%+-]+@[\w.-]+\.[a-z]{2,}|https?://|/(?:home|Users)/",
        text,
        flags=re.IGNORECASE,
    ):
        pytest.fail(
            "Manifest contains a credential marker, contact, URL, or private home path.",
            pytrace=False,
        )


def test_checker_rejects_an_unlisted_leaf(monkeypatch, capsys):
    monkeypatch.setattr(export, "tracked_files", lambda _: ["src/aido/unknown.py", "README.md"])

    assert export.main() == 1
    stdout, stderr = capsys.readouterr()
    assert stdout == "include: 1, exclude: 0, unlisted: 1\n"
    assert stderr == "Unlisted tracked path at position 2 in the sorted path list.\n"


@pytest.mark.parametrize(
    "conflicting_include",
    [".mailmap", "docs/audits/example.md", "tests/test_example_mcp_live.py"],
)
def test_checker_rejects_an_include_of_a_private_path(
    tmp_path, monkeypatch, capsys, conflicting_include
):
    manifest_path = tmp_path / export.MANIFEST_PATH
    manifest_path.parent.mkdir()
    manifest_path.write_text(
        f'include = ["{conflicting_include}"]\n'
        'exclude = [".mailmap", "docs/audits/", "tests/test_*_mcp_live.py"]\n'
        "[identity_scrub]\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(export, "tracked_files", lambda _: [])

    assert export.main(tmp_path) == 1
    stdout, stderr = capsys.readouterr()
    assert stdout == "include: 0, exclude: 0, unlisted: 0\n"
    assert stderr == "Include rules matching an exclusion: 1\n"


def test_link_check_tests_ship_with_the_public_citation_validator():
    path = export.ROOT / export.MANIFEST_PATH
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    include = set(data["include"])
    assert "tests/citation_validator/test_link_check.py" in include
    assert "src/aido/citation_validator/cli.py" in include
    assert "tests/test_citation_registration.py" not in include
