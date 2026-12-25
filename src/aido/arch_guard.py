"""Venv/host CPU-architecture mismatch guard.

An x86_64 Python venv on an Apple-Silicon (arm64) host runs transparently under
Rosetta 2. That state is silently corrupting: `uv sync` cannot install arm64-only
macOS wheels (e.g. cryptography >= 49), so it falls back to a doomed source build
and silently leaves security bumps pinned at the last wheel-available version, and
native-linking commit hooks crash with dyld errors. It never fails loud on its own.

This guard runs on every `aido` invocation (before dependency auto-update) and
exits loud with a one-line remediation the moment it detects an x86_64 interpreter
on an arm64 host. Set AIDO_NO_ARCH_CHECK=1 to disable (CI / deliberate Rosetta use).
"""

import os
import platform
import subprocess
import sys


def host_is_apple_silicon() -> bool:
    """True if the physical host is Apple Silicon, even under Rosetta translation.

    ``hw.optional.arm64`` is a hardware property, so it reads 1 on Apple Silicon
    regardless of whether the querying process is itself translated to x86_64.
    """
    if sys.platform != "darwin":
        return False
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.optional.arm64"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.stdout.strip() == "1"


def detect_arch_mismatch(*, host_is_apple_silicon: bool, process_machine: str) -> str | None:
    """Return a remediation message if the interpreter arch is wrong for the host, else None.

    The only mismatch we guard is an x86_64 interpreter on an Apple-Silicon host — the
    silently-corrupting Rosetta case. An x86_64 interpreter on a real Intel Mac is correct.
    """
    if host_is_apple_silicon and process_machine == "x86_64":
        return (
            "aido venv architecture mismatch: this Python is x86_64 but the host is "
            "Apple Silicon (arm64). Under Rosetta, `uv sync` cannot install arm64-only "
            "wheels and silently pins security bumps. Recreate the venv natively:\n"
            "    rm -rf .venv && uv sync --extra dev\n"
            "(set AIDO_NO_ARCH_CHECK=1 to bypass this check.)"
        )
    return None


def check_arch_or_exit() -> None:
    """Fail loud (SystemExit) if the running interpreter's arch mismatches the host."""
    if os.environ.get("AIDO_NO_ARCH_CHECK") == "1":
        return
    message = detect_arch_mismatch(
        host_is_apple_silicon=host_is_apple_silicon(),
        process_machine=platform.machine(),
    )
    if message is not None:
        raise SystemExit(f"  [aido] {message}")
