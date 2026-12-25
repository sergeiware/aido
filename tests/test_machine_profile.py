"""Tests for aido.machine_profile — detection, gates, and lock file logic."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from aido.aido_config import DEFAULTS, METERED_PROFILE, AidoConfigError, load_machine_profiles
from aido.machine_profile import (
    _SESSION_ID,
    canonical_host,
    detect_profile,
    machine_provisioning_help,
    resolve_profile,
)

# ---------------------------------------------------------------------------
# detect_profile
# ---------------------------------------------------------------------------


def test_detect_profile_personal_via_aido_machine_id(monkeypatch):
    monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
    assert detect_profile() == "personal-cli"


def test_detect_profile_metered_via_aido_machine_id(monkeypatch):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    assert detect_profile() == METERED_PROFILE


def test_detect_profile_metered_via_metered_2(monkeypatch):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
    assert detect_profile() == METERED_PROFILE


@pytest.mark.parametrize(
    ("host", "expected_profile"),
    [("subscription-5.example.test", "personal-cli"), ("metered-5.example.test", METERED_PROFILE)],
)
def test_detect_profile_matches_fleet_billing(monkeypatch, host, expected_profile):
    """Known fleet identities must classify according to their billing policy."""
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    assert detect_profile() == expected_profile


def test_detect_profile_no_longer_infers_personal_from_capabilities(monkeypatch):
    """Behaviour intentionally DROPPED (audit F-03 / D-10): credential presence
    never classifies a machine, even when gemini is on PATH."""
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with patch("shutil.which", return_value="/usr/local/bin/gemini"):
        assert detect_profile() == "unknown"


def test_detect_profile_no_longer_infers_metered_from_capabilities(monkeypatch):
    """Behaviour intentionally DROPPED (audit F-03 / D-10): credential presence
    never classifies a machine, even when gemini is absent from PATH."""
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    with patch("shutil.which", return_value=None):
        assert detect_profile() == "unknown"


def test_machine_provisioning_help_names_aido_machine_id_file_and_all_recognized_hosts(monkeypatch):
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    help_text = machine_provisioning_help()
    assert "AIDO_MACHINE_ID" in help_text
    assert "machine_profiles" in help_text
    for value in sorted(host for hosts in load_machine_profiles().values() for host in hosts):
        assert value in help_text


def test_detect_profile_unknown(monkeypatch):
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    with patch("shutil.which", return_value=None):
        assert detect_profile() == "unknown"


@pytest.fixture
def retired_host_renamed(monkeypatch):
    aliases = {"retired-host.example.test": "metered-4.example.test"}
    monkeypatch.setitem(DEFAULTS, "machine_host_aliases", aliases)
    return aliases


def test_detect_profile_retired_host_alias_classifies_as_metered_api(
    monkeypatch, retired_host_renamed
):
    """A renamed AIDO_MACHINE_ID value must still classify the machine.

    Falling through to "unknown" refused every metered route on a provisioned box.
    """
    monkeypatch.setenv("AIDO_MACHINE_ID", "retired-host.example.test")
    assert detect_profile() == METERED_PROFILE


def test_detect_profile_retired_host_alias_matches_its_current_name(
    monkeypatch, retired_host_renamed
):
    """The alias and the current name must not diverge in what they classify."""
    monkeypatch.setenv("AIDO_MACHINE_ID", "retired-host.example.test")
    via_alias = detect_profile()
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-4.example.test")
    assert via_alias == detect_profile() == METERED_PROFILE


def test_canonical_host_maps_deprecated_alias_to_current_name(retired_host_renamed):
    assert canonical_host("retired-host.example.test") == "metered-4.example.test"


def test_canonical_host_warns_and_names_the_fix_for_a_deprecated_alias(
    capsys, retired_host_renamed
):
    """Warn-and-map, not silent-accept — mirrors ai-harness install.sh."""
    canonical_host("retired-host.example.test")
    err = capsys.readouterr().err
    assert "retired-host.example.test" in err
    assert "metered-4.example.test" in err
    assert "AIDO_MACHINE_ID" in err


def test_canonical_host_passes_through_a_current_name_without_warning(capsys, retired_host_renamed):
    assert canonical_host("metered-4.example.test") == "metered-4.example.test"
    assert capsys.readouterr().err == ""


def test_canonical_host_passes_through_an_unrecognized_value_without_warning(
    capsys, retired_host_renamed
):
    """Classification stays the caller's decision — canonical_host only renames."""
    assert canonical_host("not-a-fleet-machine") == "not-a-fleet-machine"
    assert capsys.readouterr().err == ""


def test_canonical_host_passes_through_empty_value(capsys, retired_host_renamed):
    assert canonical_host("") == ""
    assert capsys.readouterr().err == ""


def test_deprecated_alias_is_not_itself_a_recognized_host_value(retired_host_renamed):
    """The alias must be a rename, not a second permanent spelling."""
    for hosts in load_machine_profiles().values():
        assert "retired-host.example.test" not in hosts


def test_detect_profile_unconfigured_alias_stays_unknown(monkeypatch):
    """With no machine_host_aliases config, a renamed value is not silently accepted."""
    monkeypatch.setenv("AIDO_MACHINE_ID", "retired-host.example.test")
    assert detect_profile() == "unknown"


@pytest.mark.parametrize(
    "aliases",
    ["[]", "{'': x}", "{retired-host.example.test: ''}", "{retired-host.example.test: [x]}"],
)
def test_detect_profile_rejects_invalid_alias_config(monkeypatch, aliases):
    import yaml

    monkeypatch.setitem(DEFAULTS, "machine_host_aliases", yaml.safe_load(aliases))
    monkeypatch.setenv("AIDO_MACHINE_ID", "retired-host.example.test")
    with pytest.raises(AidoConfigError, match="machine_host_aliases"):
        detect_profile()


def test_every_deprecated_alias_targets_a_recognized_host_value(retired_host_renamed):
    """Guards a typo'd alias target, which would silently classify as unknown."""
    recognized = {host for hosts in load_machine_profiles().values() for host in hosts}
    for alias, current in retired_host_renamed.items():
        assert current in recognized, f"alias {alias!r} maps to unrecognized {current!r}"


# ---------------------------------------------------------------------------
# resolve_profile — gate triggers
# ---------------------------------------------------------------------------


def test_no_gate_on_known_profile_quick_depth(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    result = resolve_profile(None, "quick", _test_input="y")
    assert result == "personal-cli"


def test_cost_gate_thorough_metered_api_confirmed(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    result = resolve_profile(None, "thorough", _test_input="y")
    assert result == METERED_PROFILE


def test_cost_gate_thorough_metered_api_aborted(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        resolve_profile(None, "thorough", _test_input="n")


def test_cost_gate_deep_metered_api(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    result = resolve_profile(None, "deep", _test_input="y")
    assert result == METERED_PROFILE


def test_no_cost_gate_normal_metered_api(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    # normal depth on metered API profile — no cost gate, should proceed without prompt
    result = resolve_profile(None, "normal")
    assert result == METERED_PROFILE


def test_cost_gate_bypassed_by_assume_yes_env(monkeypatch, tmp_path):
    # AIDO_ASSUME_YES clears the metered API profile cost gate non-interactively (no input()
    # call), so detached / CC-launched runs with no TTY can proceed. Passing no
    # _test_input forces the real interactive path; without the env bypass this
    # would call input() and raise in a no-stdin test environment.
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("AIDO_ASSUME_YES", "1")
    result = resolve_profile(None, "thorough")
    assert result == METERED_PROFILE


def test_cost_gate_not_bypassed_when_assume_yes_unset(monkeypatch, tmp_path):
    # Sanity: without AIDO_ASSUME_YES the cost gate still hard-aborts on decline.
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-2.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("AIDO_ASSUME_YES", raising=False)
    with pytest.raises(SystemExit):
        resolve_profile(None, "thorough", _test_input="n")


def test_unknown_profile_confirmed(monkeypatch, tmp_path):
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    with patch("shutil.which", return_value=None):
        result = resolve_profile(None, "quick", _test_input="y")
    assert result == "unknown"


def test_unknown_profile_aborted(monkeypatch, tmp_path):
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_FOUNDRY_API_KEY", raising=False)
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    with patch("shutil.which", return_value=None), pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")


# ---------------------------------------------------------------------------
# resolve_profile — drift gate
# ---------------------------------------------------------------------------


def test_hard_gate_profile_drift(monkeypatch, tmp_path):
    """Lock says personal-cli but machine is now metered API profile → drift gate fires."""
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))

    # Write a lock from a prior session with personal-cli
    lock = {
        "profile": "personal-cli",
        "detected_signals": {},
        "confirmed_at": "2026-01-01T00:00:00Z",
        "session_id": "old-session-id",
    }
    (tmp_path / "machine-profile.lock").write_text(json.dumps(lock))

    result = resolve_profile(None, "quick", _test_input="y")
    assert result == METERED_PROFILE


def test_drift_gate_aborted(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))

    lock = {
        "profile": "personal-cli",
        "detected_signals": {},
        "confirmed_at": "2026-01-01T00:00:00Z",
        "session_id": "old-session-id",
    }
    (tmp_path / "machine-profile.lock").write_text(json.dumps(lock))

    with pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")


# ---------------------------------------------------------------------------
# resolve_profile — session-scope clearance (no re-gate same session)
# ---------------------------------------------------------------------------


def test_no_gate_same_session_id(monkeypatch, tmp_path):
    """Lock with the current session_id — gate already cleared, no re-prompt."""
    monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))

    lock = {
        "profile": "personal-cli",
        "detected_signals": {},
        "confirmed_at": "2026-01-01T00:00:00Z",
        "session_id": _SESSION_ID,
    }
    (tmp_path / "machine-profile.lock").write_text(json.dumps(lock))

    # No _test_input — would raise if a gate fires
    result = resolve_profile(None, "quick")
    assert result == "personal-cli"


# ---------------------------------------------------------------------------
# resolve_profile — --profile flag
# ---------------------------------------------------------------------------


def test_profile_flag_matches_detection(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    result = resolve_profile("personal-cli", "quick")
    assert result == "personal-cli"


def test_profile_flag_contradicts_detection_confirmed(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    # Flag says personal-cli but detection says metered API profile → mismatch gate
    result = resolve_profile("personal-cli", "quick", _test_input="y")
    assert result == "personal-cli"


def test_profile_flag_contradicts_detection_aborted(monkeypatch, tmp_path):
    monkeypatch.setenv("AIDO_MACHINE_ID", "metered-1.example.test")
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        resolve_profile("personal-cli", "quick", _test_input="n")


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
