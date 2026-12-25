"""Memory-guard setup failures must not leak their notice directory."""

import os
import subprocess
import sys
from pathlib import Path


def test_notice_directory_removed_after_configuration_failure(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (project / "pytest.ini").write_text("[pytest]\n")
    (project / "test_probe.py").write_text("def test_probe(): pass\n")
    (tmp_path / "fail_notice_setup.py").write_text(
        "from pathlib import Path\n"
        "def pytest_load_initial_conftests():\n"
        "    original = Path.touch\n"
        "    def touch(path, *args, **kwargs):\n"
        "        if path.name == 'notices':\n"
        "            raise OSError('injected notice failure')\n"
        "        return original(path, *args, **kwargs)\n"
        "    Path.touch = touch\n"
    )
    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), str(Path(__file__).resolve().parents[1])])
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = str(scratch)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "pytest_memory_guard", "-p", "fail_notice_setup"],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "injected notice failure" in result.stdout + result.stderr
    assert list(scratch.iterdir()) == []
