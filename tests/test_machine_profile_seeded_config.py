"""Billing-profile behaviour when the only policy is a config written by the fleet seed.

The fleet installer seeds ``machine_profiles`` and ``machine_host_aliases`` into the
projects-wide ``.aido/config.yaml`` from its machine registry. ``SEEDED_CONFIG`` keeps the
shape that seed renders (block lists, the legacy metered label, an alias map, an excluded
host left out) with neutral host ids, and every behaviour here reads that file alone.
"""

from __future__ import annotations

import builtins
import json

import pytest

from aido.aido_config import DEFAULTS, METERED_PROFILE, SUBSCRIPTION_PROFILE
from aido.machine_profile import (
    _SESSION_ID,
    announce_profile,
    detect_profile,
    machine_provisioning_help,
    resolve_profile,
)

SEEDED_CONFIG = (
    'doppler_project: "fleet-project"\n'
    "machine_profiles:\n"
    "  personal-cli:\n"
    "    - sub-host-1\n"
    "    - sub-host-2\n"
    "  \x62ms-api:\n"
    "    - api-host-1\n"
    "    - api-host-2\n"
    "machine_host_aliases:\n"
    "  api-host-old: api-host-1\n"
)


@pytest.fixture
def seeded(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    repo = projects / "repo"
    (repo / ".git").mkdir(parents=True)
    config = projects / ".aido/config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(SEEDED_CONFIG, encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    monkeypatch.setenv("AIDO_DATA_DIR", str(tmp_path / "data"))
    assert DEFAULTS["machine_profiles"] == {}
    assert DEFAULTS["machine_host_aliases"] == {}
    return config


@pytest.fixture
def no_prompt(monkeypatch):
    def refuse(*_args):
        pytest.fail("a gate prompted where none should fire")

    monkeypatch.setattr(builtins, "input", refuse)


def _lock(tmp_path):
    return tmp_path / "data" / "machine-profile.lock"


def _write_lock(tmp_path, profile, session_id):
    path = _lock(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "profile": profile,
                "detected_signals": {},
                "confirmed_at": "2026-01-01T00:00:00Z",
                "session_id": session_id,
            }
        )
    )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("sub-host-1", SUBSCRIPTION_PROFILE),
        ("sub-host-2", SUBSCRIPTION_PROFILE),
        ("api-host-1", METERED_PROFILE),
        ("api-host-2", METERED_PROFILE),
    ],
)
def test_given_seeded_config_when_machine_is_seeded_then_detect_profile_returns_its_profile(
    seeded, monkeypatch, host, expected
):
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    assert detect_profile() == expected


@pytest.mark.parametrize("host", ["excluded-host", "api-host-old-typo", "api-host"])
def test_given_seeded_config_when_machine_is_not_in_it_then_detect_profile_returns_unknown(
    seeded, monkeypatch, host
):
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    assert detect_profile() == "unknown"
    with pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")


def test_given_seeded_config_when_machine_is_unset_then_detect_profile_returns_unknown(seeded):
    assert detect_profile() == "unknown"


def test_given_seeded_alias_when_detecting_profile_then_it_resolves_to_its_machines_profile(
    seeded, monkeypatch, capsys
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-old")
    assert detect_profile() == METERED_PROFILE
    assert "AIDO_MACHINE_ID=api-host-old was renamed to api-host-1" in capsys.readouterr().err


def test_given_seeded_config_when_a_gate_clears_then_lock_records_profile_and_session(
    seeded, monkeypatch, tmp_path, no_prompt
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-2")
    assert resolve_profile(None, "quick") == METERED_PROFILE
    lock = json.loads(_lock(tmp_path).read_text())
    assert lock["profile"] == METERED_PROFILE
    assert lock["session_id"] == _SESSION_ID
    assert lock["detected_signals"]["machine_id"] == "api-host-2"
    assert lock["detected_signals"]["machine_id_source"] == "env"
    assert resolve_profile(None, "thorough") == METERED_PROFILE


def test_given_seeded_config_when_same_session_lock_matches_then_no_gate_fires(
    seeded, monkeypatch, tmp_path, no_prompt
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-1")
    _write_lock(tmp_path, METERED_PROFILE, _SESSION_ID)
    assert resolve_profile(None, "deep") == METERED_PROFILE


def test_given_seeded_config_when_same_session_lock_disagrees_then_it_regates(
    seeded, monkeypatch, tmp_path
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-1")
    _write_lock(tmp_path, SUBSCRIPTION_PROFILE, _SESSION_ID)
    with pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")
    assert resolve_profile(None, "quick", _test_input="y") == METERED_PROFILE
    assert json.loads(_lock(tmp_path).read_text())["profile"] == METERED_PROFILE


def test_given_seeded_config_when_prior_session_lock_drifted_then_drift_gate_fires(
    seeded, monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-1")
    _write_lock(tmp_path, SUBSCRIPTION_PROFILE, "earlier-session")
    with pytest.raises(SystemExit):
        resolve_profile(None, "quick", _test_input="n")
    assert "Machine profile changed since last confirmed run" in capsys.readouterr().err
    assert resolve_profile(None, "quick", _test_input="y") == METERED_PROFILE
    lock = json.loads(_lock(tmp_path).read_text())
    assert (lock["profile"], lock["session_id"]) == (METERED_PROFILE, _SESSION_ID)


def test_given_seeded_config_when_prior_session_lock_matches_then_no_drift_gate(
    seeded, monkeypatch, tmp_path, no_prompt
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "sub-host-1")
    _write_lock(tmp_path, SUBSCRIPTION_PROFILE, "earlier-session")
    assert resolve_profile(None, "quick") == SUBSCRIPTION_PROFILE


@pytest.mark.parametrize("depth", ["thorough", "deep"])
def test_given_seeded_metered_machine_when_depth_is_billable_then_cost_gate_fires(
    seeded, monkeypatch, capsys, depth
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-1")
    with pytest.raises(SystemExit):
        resolve_profile(None, depth, _test_input="n")
    assert "this run is billable" in capsys.readouterr().err
    assert resolve_profile(None, depth, _test_input="y") == METERED_PROFILE


@pytest.mark.parametrize(("host", "depth"), [("api-host-1", "normal"), ("sub-host-1", "deep")])
def test_given_seeded_config_when_run_is_not_billable_then_no_cost_gate(
    seeded, monkeypatch, no_prompt, host, depth
):
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    assert resolve_profile(None, depth) == detect_profile()


@pytest.mark.parametrize(
    ("host", "flag", "expected"),
    [
        ("api-host-1", "subscription", SUBSCRIPTION_PROFILE),
        ("sub-host-2", "metered-api", METERED_PROFILE),
    ],
)
def test_given_seeded_config_when_profile_flag_contradicts_detection_then_gate_fires(
    seeded, monkeypatch, tmp_path, capsys, host, flag, expected
):
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    with pytest.raises(SystemExit):
        resolve_profile(flag, "quick", _test_input="n")
    assert "Profile mismatch" in capsys.readouterr().err
    assert resolve_profile(flag, "quick", _test_input="y") == expected
    assert json.loads(_lock(tmp_path).read_text())["profile"] == expected


def test_given_seeded_config_when_profile_flag_matches_detection_then_no_gate(
    seeded, monkeypatch, no_prompt
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "api-host-2")
    assert resolve_profile("metered-api", "quick") == METERED_PROFILE


@pytest.mark.parametrize(
    ("host", "label"), [("sub-host-1", "subscription"), ("api-host-1", METERED_PROFILE)]
)
def test_given_seeded_config_when_announcing_detected_profile_then_one_receipt_line(
    seeded, monkeypatch, capsys, host, label
):
    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    announce_profile(detect_profile(), "research.yaml")
    assert capsys.readouterr().err == f"[aido] profile: {label} → research.yaml\n"
    announce_profile(detect_profile(), None)
    assert capsys.readouterr().err == f"[aido] profile: {label} → (default)\n"


def test_given_seeded_config_when_rendering_provisioning_help_then_it_lists_the_seeded_names(
    seeded, monkeypatch
):
    monkeypatch.setenv("AIDO_MACHINE_ID", "excluded-host")
    help_text = machine_provisioning_help()
    assert "AIDO_MACHINE_ID='excluded-host'" in help_text
    assert (
        "Recognized AIDO_MACHINE_ID values: api-host-1, api-host-2, sub-host-1, sub-host-2.\n"
        in help_text
    )
    seeded.write_text(
        SEEDED_CONFIG.replace("    - api-host-2\n", "    - api-host-3\n"), encoding="utf-8"
    )
    assert (
        "Recognized AIDO_MACHINE_ID values: api-host-1, api-host-3, sub-host-1, sub-host-2.\n"
        in machine_provisioning_help()
    )
