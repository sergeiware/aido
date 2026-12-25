"""TASK-0: `aido --help` must not crash on a legacy cp1252 Windows console.

The top-level help prints `→` (U+2192) in several subcommand help strings. On
the legacy Windows console (cp1252) that raised UnicodeEncodeError, crashing
`aido --help` (subcommands were unaffected). The fix reconfigures stdout/stderr
to UTF-8 at the start of ``main()`` via ``_force_utf8_output``.
"""

import io
import sys

import pytest

from aido.cli import _force_utf8_output, main


def _cp1252_stream() -> io.TextIOWrapper:
    """A text stream backed by BytesIO that encodes as cp1252 (like the legacy
    Windows console) — writing `→` to it raises UnicodeEncodeError."""
    return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="")


class TestForceUtf8Output:
    def test_reconfigures_cp1252_stream_so_arrow_encodes(self, monkeypatch):
        stream = _cp1252_stream()
        assert stream.encoding.lower() in ("cp1252", "windows-1252")
        monkeypatch.setattr(sys, "stdout", stream)
        monkeypatch.setattr(sys, "stderr", stream)

        _force_utf8_output()

        assert sys.stdout.encoding.lower() == "utf-8"
        # Would raise UnicodeEncodeError before the reconfigure.
        sys.stdout.write("→")
        sys.stdout.flush()

    def test_safe_when_stream_lacks_reconfigure(self, monkeypatch):
        # Failure path: a stdout without .reconfigure (e.g. a plain StringIO, as
        # under some capture setups) must not raise — the helper degrades quietly.
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        monkeypatch.setattr(sys, "stderr", io.StringIO())
        _force_utf8_output()  # must not raise


class TestHelpDoesNotCrashOnCp1252:
    def test_help_exits_zero_on_cp1252_console(self, monkeypatch):
        monkeypatch.setenv("AIDO_NO_DEP_CHECK", "1")
        out = _cp1252_stream()
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", out)
        monkeypatch.setattr(sys, "argv", ["aido", "--help"])

        # Before the fix this raised UnicodeEncodeError (printing `→`) instead of
        # exiting cleanly; argparse's --help action exits 0 on success.
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

        out.flush()
        rendered = out.buffer.getvalue().decode("utf-8")
        assert "aido" in rendered
        assert "→" in rendered  # an arrow-bearing help line was emitted without crashing
