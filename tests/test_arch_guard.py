"""Tests for the venv/host arch-mismatch guard.

Regression backstop for the silent bug class where an x86_64 venv on an arm64
host runs under Rosetta, source-builds arm64-only wheels (e.g. cryptography 49),
and silently pins security bumps + crashes native-linking commit hooks.
"""

import pytest

from aido.arch_guard import (
    check_arch_or_exit,
    detect_arch_mismatch,
)


class TestDetectArchMismatch:
    """Pure detection logic — no environment access."""

    def test_x86_process_on_apple_silicon_returns_remediation(self):
        msg = detect_arch_mismatch(host_is_apple_silicon=True, process_machine="x86_64")
        assert msg is not None
        # Must tell the user how to fix it.
        assert "uv sync" in msg
        assert ".venv" in msg

    def test_native_arm64_returns_none(self):
        assert detect_arch_mismatch(host_is_apple_silicon=True, process_machine="arm64") is None

    def test_intel_mac_x86_process_returns_none(self):
        # A real Intel Mac running x86_64 python is correct — not a mismatch.
        assert detect_arch_mismatch(host_is_apple_silicon=False, process_machine="x86_64") is None

    def test_intel_mac_arm64_process_returns_none(self):
        assert detect_arch_mismatch(host_is_apple_silicon=False, process_machine="arm64") is None


class TestCheckArchOrExit:
    """Runtime wrapper — gathers host/process facts and exits loud on mismatch."""

    def test_raises_systemexit_on_mismatch(self, monkeypatch):
        monkeypatch.delenv("AIDO_NO_ARCH_CHECK", raising=False)
        monkeypatch.setattr("aido.arch_guard.host_is_apple_silicon", lambda: True)
        monkeypatch.setattr("aido.arch_guard.platform.machine", lambda: "x86_64")
        with pytest.raises(SystemExit):
            check_arch_or_exit()

    def test_noop_on_native_arm64(self, monkeypatch):
        monkeypatch.delenv("AIDO_NO_ARCH_CHECK", raising=False)
        monkeypatch.setattr("aido.arch_guard.host_is_apple_silicon", lambda: True)
        monkeypatch.setattr("aido.arch_guard.platform.machine", lambda: "arm64")
        check_arch_or_exit()  # must not raise

    def test_noop_on_intel_mac(self, monkeypatch):
        monkeypatch.delenv("AIDO_NO_ARCH_CHECK", raising=False)
        monkeypatch.setattr("aido.arch_guard.host_is_apple_silicon", lambda: False)
        monkeypatch.setattr("aido.arch_guard.platform.machine", lambda: "x86_64")
        check_arch_or_exit()  # must not raise

    def test_escape_hatch_disables_check(self, monkeypatch):
        monkeypatch.setenv("AIDO_NO_ARCH_CHECK", "1")
        monkeypatch.setattr("aido.arch_guard.host_is_apple_silicon", lambda: True)
        monkeypatch.setattr("aido.arch_guard.platform.machine", lambda: "x86_64")
        check_arch_or_exit()  # escape hatch wins — must not raise
