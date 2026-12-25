import sys
from pathlib import Path
from subprocess import run

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/pr_check.py"


@pytest.mark.parametrize(
    ("changed", "selected", "returncode", "summary"),
    [
        ("src/pkg/widget.py", {"test_importer", "test_widget_extra"}, 0, "2 passed"),
        ("tests/test_changed.py", {"test_changed"}, 1, "1 failed"),
        ("README.md", {"none"}, 0, "Selected tests: none"),
        ("uv.lock", None, 1, "1 failed, 2 passed, 1 deselected"),
    ],
)
def test_pr_check(tmp_path, monkeypatch, changed, selected, returncode, summary):
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    files = {
        "src/pkg/widget.py": "VALUE = 1\n",
        "pytest.ini": "[pytest]\npythonpath = src\nmarkers = integration\n",
        "tests/test_importer.py": (
            "def test_importer():\n    from pkg import widget\n\n    assert widget.VALUE == 1\n"
        ),
        "tests/test_widget_extra.py": "def test_widget():\n    assert True\n",
        "tests/test_changed.py": "def test_changed():\n    assert False\n",
        "tests/test_integration.py": (
            "import pytest\n\n\n@pytest.mark.integration\ndef test_integration():\n    assert False\n"
        ),
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    result = run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        input=f"{changed}\0".encode(),
        capture_output=True,
    )

    output = result.stdout.decode()
    assert result.returncode == returncode, output + result.stderr.decode()
    line = next(line for line in output.splitlines() if line.startswith("Selected tests:"))
    if selected is None:
        assert line == "Selected tests: fast set (excluding integration and live tests)"
    else:
        assert {Path(name).stem for name in line.split()[2:]} == selected
    assert summary in output


def test_pr_check_rejects_unformatted_change(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/widget.py").write_text("VALUE=1\n", encoding="utf-8")

    result = run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        input=b"scripts/widget.py\0",
        capture_output=True,
    )

    assert result.returncode == 1
    assert b"scripts/widget.py" in result.stdout
    assert b"1 file would be reformatted" in result.stdout
