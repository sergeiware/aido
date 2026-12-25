"""Resolve the configured billing profile and confirm research billing gates.

The identity resolver reads AIDO_MACHINE_ID or the configured marker file.
Aliases and billing profiles come from the two-level aido configuration.
Unlisted hosts remain unknown.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

import structlog

from aido.aido_config import (
    METERED_PROFILE,
    PROFILE_CONFIG_NAMES,
    SUBSCRIPTION_PROFILE,
    load_machine_host_aliases,
    load_machine_profiles,
)
from aido.aido_config import (
    ProfileName as ProfileName,
)
from aido.machine_identity import machine_id, resolve_machine_id
from aido.route_labels import normalize_profile_name

log = structlog.get_logger("aido.machine_profile")


def canonical_host(host: str) -> str:
    """Resolve a renamed host ID through machine_host_aliases, with a warning."""
    current = load_machine_host_aliases().get(host)
    if current is None:
        return host
    sys.stderr.write(
        f"[aido] [warn] AIDO_MACHINE_ID={host} was renamed to {current}.\n"
        f"              Update AIDO_MACHINE_ID or the configured marker file.\n"
    )
    return current


# Depths where metered API triggers a cost-warning hard gate
_COST_GATE_DEPTHS = frozenset({"thorough", "deep"})

# Module-level session ID — generated once per process, persisted to lock on gate clearance
_SESSION_ID: str = str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def detect_profile() -> ProfileName:
    """Detect the billing profile from the resolved host ID and current config."""
    host = canonical_host(machine_id())

    profiles = load_machine_profiles()
    if host and host in profiles.get(METERED_PROFILE, []):
        return METERED_PROFILE

    if host and host in profiles.get(SUBSCRIPTION_PROFILE, []):
        return SUBSCRIPTION_PROFILE

    # An unset or unrecognised host is authoritative evidence that this is not a
    # profile aido knows how to bill safely.  Never infer authorization from the
    # credentials whose use would need that authorization.
    return "unknown"


def _detection_signals() -> dict:
    # Recorded for diagnosis only (e.g. the lock file) — NOT detection inputs.
    # ``machine_id_source`` is what makes a marker-resolved run distinguishable
    # from an env-resolved one when reading a lock file after the fact.
    resolved, source = resolve_machine_id()
    return {
        "AIDO_MACHINE_ID": os.environ.get("AIDO_MACHINE_ID", ""),
        "machine_id": resolved,
        "machine_id_source": source,
        "gemini_on_path": shutil.which("gemini") is not None,
        "api_key_set": bool(
            os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_FOUNDRY_API_KEY")
        ),
    }


def machine_provisioning_help() -> str:
    """Actionable remediation text for a machine aido cannot classify.

    Uses the same machine_profiles config as detection; auth.py must not restate it.
    """
    host, source = resolve_machine_id()
    if not host:
        observed = "no identity from AIDO_MACHINE_ID or AIDO_MACHINE_ID_FILE"
    elif source == "marker":
        observed = f"AIDO_MACHINE_ID_FILE identifies {host!r}, which is not configured"
    else:
        observed = f"AIDO_MACHINE_ID={host!r}"
    profiles = load_machine_profiles()
    recognized = ", ".join(sorted({host for hosts in profiles.values() for host in hosts}))
    return (
        f"[aido] Machine not provisioned: {observed}.\n"
        "aido refuses every metered route on an unclassified machine rather than "
        "guessing how a call would be billed.\n"
        f"Recognized AIDO_MACHINE_ID values: {recognized}.\n"
        "To fix, either:\n"
        "  - set AIDO_MACHINE_ID or AIDO_MACHINE_ID_FILE for a recognized host, or\n"
        f"  - add the host under machine_profiles.{METERED_PROFILE} (metered API) or "
        "machine_profiles.subscription (subscription) in .aido/config.yaml "
        "(per-repo overrides projects-wide).\n"
        "aido never infers this classification from which credentials happen to be present."
    )


# ---------------------------------------------------------------------------
# Lock file
# ---------------------------------------------------------------------------


def _lock_path() -> Path:
    data_dir = Path(os.environ.get("AIDO_DATA_DIR", Path.home() / ".aido"))
    return data_dir / "machine-profile.lock"


def _read_lock() -> dict | None:
    p = _lock_path()
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001 — invalid cache data is intentionally ignored
        return None


def _write_lock(profile: ProfileName) -> None:
    lock = {
        "profile": profile,
        "detected_signals": _detection_signals(),
        "confirmed_at": datetime.now(UTC).isoformat(),
        "session_id": _SESSION_ID,
    }
    p = _lock_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(lock, indent=2))


def reset_lock() -> None:
    """Delete the machine profile lock file (used by `aido profile --reset`)."""
    p = _lock_path()
    if p.exists():
        p.unlink()
        sys.stderr.write("[aido] Machine profile lock reset.\n")
    else:
        sys.stderr.write("[aido] No lock file found.\n")


# ---------------------------------------------------------------------------
# Announcement
# ---------------------------------------------------------------------------


def announce_profile(profile: ProfileName, config_file: str | None) -> None:
    """Print a one-line receipt. Always fires — cannot be silenced."""
    cfg = config_file or "(default)"
    label = next(
        (name for name, value in PROFILE_CONFIG_NAMES.items() if value == profile), profile
    )
    sys.stderr.write(f"[aido] profile: {label} → {cfg}\n")


# ---------------------------------------------------------------------------
# Gate logic
# ---------------------------------------------------------------------------


def _assume_yes() -> bool:
    """True when AIDO_ASSUME_YES opts into non-interactive gate confirmation.

    Lets detached / CC-launched runs with no TTY (e.g. backgrounded
    `aido research -d thorough` on a metered API host) clear the cost gate and other
    profile gates without an interactive prompt. Opt-in only — aido never sets it
    itself — so it cannot silently auto-approve a billable run; the launcher must
    set it explicitly, and the gate still logs the auto-confirmation loudly.
    """
    return os.environ.get("AIDO_ASSUME_YES", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
        "on",
    )


def _prompt_gate(message: str) -> bool:
    """Print message and prompt [y/N]. Returns True if user confirmed."""
    sys.stderr.write(f"{message}\n")
    if _assume_yes():
        sys.stderr.write("Confirm? [y/N]: y  [auto-confirmed via AIDO_ASSUME_YES]\n")
        return True
    try:
        answer = input("Confirm? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in ("y", "yes")


def resolve_profile(
    profile_flag: str | None,
    depth_key: str,
    *,
    _test_input: str | None = None,
) -> ProfileName:
    """Detect profile, check gates, write lock on clearance.

    Args:
        profile_flag: Value of --profile CLI flag, or None.
        depth_key: Research depth (quick, normal, thorough, deep, dual).
        _test_input: Override for interactive input in tests ("y" or "n").

    Returns:
        Confirmed profile name.

    Raises:
        SystemExit(1) if user aborts a hard gate.
    """
    detected = detect_profile()

    # --profile flag: if it matches detection, no gate needed
    if profile_flag is not None:
        profile_flag = normalize_profile_name(profile_flag)
        if detected in (profile_flag, "unknown"):
            profile = profile_flag
            _write_lock(profile)
            return profile
        # Contradiction: flag disagrees with detection → hard gate
        if not _gate(
            f"[aido] ⚠  Profile mismatch:\n"
            f"       --profile flag:  {profile_flag}\n"
            f"       Detected:        {detected}\n"
            f"       Proceeding with --profile value.",
            _test_input=_test_input,
        ):
            raise SystemExit(1)
        _write_lock(profile_flag)
        return profile_flag

    # Check if same session already cleared this gate
    lock = _read_lock()
    if lock and lock.get("session_id") == _SESSION_ID:
        locked_profile = lock["profile"]
        if locked_profile == detected:
            return locked_profile
        # Same session but detected profile changed (e.g. gemini installed mid-session) — re-gate
        if not _gate(
            f"[aido] ⚠  Profile changed mid-session:\n"
            f"       Lock:     {locked_profile}\n"
            f"       Detected: {detected}",
            _test_input=_test_input,
        ):
            raise SystemExit(1)
        _write_lock(detected)
        return detected

    # Check lock from a prior session for drift
    if lock and lock.get("profile") != detected:
        if not _gate(
            f"[aido] ⚠  Machine profile changed since last confirmed run:\n"
            f"       Was:  {lock['profile']}  (confirmed {lock.get('confirmed_at', '?')})\n"
            f"       Now:  {detected}",
            _test_input=_test_input,
        ):
            raise SystemExit(1)
        _write_lock(detected)
        return detected

    # Unknown profile → always gate
    if detected == "unknown":
        if not _gate(
            "[aido] ⚠  Cannot determine machine profile.\n"
            f"       {machine_provisioning_help().splitlines()[0]}\n"
            "       Configure machine_profiles in .aido/config.yaml and set AIDO_MACHINE_ID\n"
            "       or AIDO_MACHINE_ID_FILE,\n"
            f"       or pass --profile subscription|{METERED_PROFILE}.",
            _test_input=_test_input,
        ):
            raise SystemExit(1)
        # User confirmed unknown — can't write a useful lock, but continue with what we have
        return "unknown"

    # Cost gate: thorough/deep on a metered API
    if (
        depth_key in _COST_GATE_DEPTHS
        and detected == METERED_PROFILE
        and not _gate(
            f"[aido] ⚠  {depth_key} depth on a metered API backend — this run is billable.\n"
            f"       Claude API calls will be charged to your API key.",
            _test_input=_test_input,
        )
    ):
        raise SystemExit(1)

    _write_lock(detected)
    return detected


def _gate(message: str, *, _test_input: str | None = None) -> bool:
    """Display a hard gate message and wait for confirmation."""
    sys.stderr.write(f"\n{message}\n")
    if _test_input is not None:
        answer = _test_input.strip().lower()
        sys.stderr.write(f"Confirm? [y/N]: {answer}\n")
        return answer in ("y", "yes")
    return _prompt_gate("")
