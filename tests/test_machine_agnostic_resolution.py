"""Machine/host-agnostic resolution of identity, projects root, and tool paths.

Every test here runs under a *different* machine identity, home directory and
projects root than the host executing it, so a pass cannot come from the
developer's ambient environment. The hazard class is the one
``tests/conftest.py::_aido_billing_route_env_isolation`` already documents: a
fact baked in at authoring time reads as a measurement at runtime.
"""

from __future__ import annotations

import pytest

from aido import aido_config, machine_identity, machine_profile


@pytest.fixture
def marker(tmp_path, monkeypatch):
    """Point the fleet machine-marker seam at a writable path under tmp_path."""
    path = tmp_path / "runtime" / "machine-id"
    path.parent.mkdir(parents=True)
    monkeypatch.setenv("AIDO_MACHINE_ID_FILE", str(path))
    return path


# ---------------------------------------------------------------------------
# Machine identity: explicit environment value, configured marker, then unset
# ---------------------------------------------------------------------------


def test_given_aido_machine_id_env_when_resolving_machine_id_then_env_wins_over_marker(
    marker, monkeypatch
):
    marker.write_text("metered-4.example.test\n", encoding="utf-8")
    monkeypatch.setenv("AIDO_MACHINE_ID", "subscription-1.example.test")

    assert machine_identity.resolve_machine_id() == ("subscription-1.example.test", "env")


def test_given_no_aido_machine_id_env_when_marker_present_then_machine_id_comes_from_marker(
    marker, monkeypatch
):
    """A process without an exported ID can use its configured marker."""
    marker.write_text("  metered-4.example.test \n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    assert machine_identity.resolve_machine_id() == ("metered-4.example.test", "marker")


def test_given_neither_env_nor_marker_when_resolving_then_source_is_unset(marker, monkeypatch):
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    assert not marker.exists()

    assert machine_identity.resolve_machine_id() == ("", "unset")


def test_given_empty_marker_file_when_resolving_then_source_is_unset(marker, monkeypatch):
    """An empty marker is a provisioning defect, not an identity."""
    marker.write_text("\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    assert machine_identity.resolve_machine_id() == ("", "unset")


def test_given_marker_naming_recognized_host_when_detecting_profile_then_classified(
    marker, monkeypatch
):
    """A fully provisioned host must not be unclassifiable merely because the
    env var is not exported into this process (hooks, systemd, detached runs)."""
    marker.write_text("subscription-1.example.test\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    assert machine_profile.detect_profile() == "personal-cli"


def test_given_marker_naming_unrecognized_host_when_detecting_profile_then_still_unknown(
    marker, monkeypatch
):
    """Reading the marker must not weaken the fail-closed rule for a host aido
    cannot classify for billing."""
    marker.write_text("some-new-box\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    assert machine_profile.detect_profile() == "unknown"


def test_given_identity_from_marker_when_recording_signals_then_source_is_recorded(
    marker, monkeypatch
):
    """The lock file must say where the identity came from, so a marker-resolved
    run is distinguishable from an env-resolved one."""
    marker.write_text("subscription-1.example.test\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    signals = machine_profile._detection_signals()

    assert signals["machine_id"] == "subscription-1.example.test"
    assert signals["machine_id_source"] == "marker"


# ---------------------------------------------------------------------------
# Telemetry must never invent a machine identity from the hostname
# ---------------------------------------------------------------------------


def test_given_no_machine_marker_when_ingesting_usage_then_label_is_not_the_hostname(
    marker, monkeypatch
):
    """A hostname names a lease, not a fleet machine: an EC2 host reports
    ``lease-192-0-2-10`` and every event is attributed to an ephemeral identity."""
    import socket

    from aido.gemini import client as gemini_client

    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.setenv("AIDO_PLATFORM_API_URL", "https://example.invalid")
    monkeypatch.setenv("AIDO_PLATFORM_API_KEY", "test-key")
    monkeypatch.setattr(socket, "gethostname", lambda: "lease-192-0-2-10")

    captured: dict = {}

    def _capture(url, **kwargs):
        captured.update(kwargs.get("json") or {})

    import httpx

    monkeypatch.setattr(httpx, "post", _capture)

    gemini_client._ingest_usage_event(
        gemini_client.GeminiResult(model="gemini-3-pro", success=True, tier_name="oauth")
    )

    assert captured, "no usage event was posted"
    assert captured["events"][0]["machine"] != "lease-192-0-2-10"
    assert captured["events"][0]["machine"] == "unknown"


def test_given_marker_only_when_ingesting_usage_then_label_is_the_marker_identity(
    marker, monkeypatch
):
    from aido.gemini import client as gemini_client

    marker.write_text("host-a\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)
    monkeypatch.setenv("AIDO_PLATFORM_API_URL", "https://example.invalid")
    monkeypatch.setenv("AIDO_PLATFORM_API_KEY", "test-key")

    captured: dict = {}

    import httpx

    monkeypatch.setattr(httpx, "post", lambda url, **kw: captured.update(kw.get("json") or {}))

    gemini_client._ingest_usage_event(
        gemini_client.GeminiResult(model="gemini-3-pro", success=True, tier_name="oauth")
    )

    assert captured["events"][0]["machine"] == "host-a"


# ---------------------------------------------------------------------------
# The metered profile host list must have exactly one definition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "metered-1.example.test",
        "metered-2.example.test",
        "metered-3.example.test",
        "metered-4.example.test",
        "metered-5.example.test",
    ],
)
def test_given_metered_host_when_selecting_usage_backend_then_backend_is_local(host, monkeypatch):
    """``usage_db`` carried its own copy of the metered host set and it had drifted:
    metered-4.example.test and metered-3.example.test are metered API profile to machine_profile yet did
    not select the local backend."""
    from aido.tracking.usage_db import _default_backend_name

    monkeypatch.setenv("AIDO_MACHINE_ID", host)
    monkeypatch.setenv("AIDO_PLATFORM_API_URL", "https://example.invalid")
    monkeypatch.setenv("AIDO_PLATFORM_API_KEY", "test-key")

    assert _default_backend_name() == "local"


def test_given_metered_host_from_marker_when_selecting_usage_backend_then_backend_is_local(
    marker, monkeypatch
):
    from aido.tracking.usage_db import _default_backend_name

    marker.write_text("metered-3.example.test\n", encoding="utf-8")
    monkeypatch.delenv("AIDO_MACHINE_ID", raising=False)

    assert _default_backend_name() == "local"


# ---------------------------------------------------------------------------
# Projects root configuration
# ---------------------------------------------------------------------------


def test_given_projects_dir_set_when_resolving_projects_root_then_projects_dir_wins(
    tmp_path, monkeypatch
):
    real = tmp_path / "volume" / "projects"
    real.mkdir(parents=True)

    monkeypatch.setenv("PROJECTS_DIR", str(real))
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)

    assert aido_config.projects_root() == real.resolve()


def test_given_aido_project_root_set_when_resolving_projects_root_then_it_outranks_projects_dir(
    tmp_path, monkeypatch
):
    repo = tmp_path / "checkout" / "aido"
    repo.mkdir(parents=True)
    other = tmp_path / "volume" / "projects"
    other.mkdir(parents=True)

    monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
    monkeypatch.setenv("PROJECTS_DIR", str(other))

    assert aido_config.projects_root() == repo.resolve().parent


# ---------------------------------------------------------------------------
# Fleet-scan CLI defaults and sibling-repo lookups follow the resolved root
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", ["sync-ac-rules", "migrate-all-projects"])
def test_given_projects_dir_set_when_parsing_fleet_scan_command_then_base_dir_default_follows_it(
    command, tmp_path, monkeypatch
):
    import argparse

    from aido import cli_doc_contract

    real = tmp_path / "volume" / "projects"
    real.mkdir(parents=True)
    monkeypatch.setenv("PROJECTS_DIR", str(real))
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)

    parser = argparse.ArgumentParser()
    cli_doc_contract.register_subparsers(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args([command])

    assert aido_config.projects_root() == real.resolve()
    assert args.base_dir == str(real.resolve())


def test_given_projects_dir_set_when_locating_platform_db_then_it_is_under_the_resolved_root(
    tmp_path, monkeypatch
):
    from aido.editor import db as editor_db

    real = tmp_path / "volume" / "projects"
    config = real / ".aido" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("platform:\n  module: example_platform\n", encoding="utf-8")
    monkeypatch.setenv("PROJECTS_DIR", str(real))
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.delenv("AIDO_PLATFORM_DB_PATH", raising=False)

    assert (
        editor_db._platform_db_path() == real.resolve() / "example-platform" / "example_platform.db"
    )


# ---------------------------------------------------------------------------
# Tool paths: the probe and the spawn must resolve the same cx
# ---------------------------------------------------------------------------


def test_given_aido_cx_path_set_when_resolving_the_spawned_cx_then_the_override_is_honoured(
    tmp_path, monkeypatch
):
    """auth.py honours AIDO_CX_PATH and its own comment requires codex_cli to
    stay consistent with it, but codex_cli bound ~/.claude/bin/cx at import.

    The shared definition lives in ``aido.tool_paths`` rather than in either
    layer: ``auth`` may not import ``aido.backends._adapters`` (only
    ``build_dispatcher`` may), so putting it in the adapter would trade this bug
    for a layering violation.
    """
    from aido.backends._adapters import codex_cli
    from aido.tool_paths import cx_path

    custom = tmp_path / "tools" / "cx"
    custom.parent.mkdir(parents=True)
    custom.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("AIDO_CX_PATH", str(custom))

    assert cx_path() == custom
    assert codex_cli.cx_path is cx_path


def test_given_aido_cx_path_set_when_probing_and_spawning_then_both_agree(tmp_path, monkeypatch):
    from aido import auth
    from aido.backends._adapters import codex_cli

    custom = tmp_path / "tools" / "cx"
    custom.parent.mkdir(parents=True)
    custom.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("AIDO_CX_PATH", str(custom))

    assert auth._codex_subscription_available() is True
    assert codex_cli.cx_path() == custom
    assert auth.cx_path is codex_cli.cx_path


def test_given_projects_dir_set_when_resolving_background_runs_dir_then_it_follows_the_root(
    tmp_path, monkeypatch
):
    from aido import cli

    real = tmp_path / "volume" / "projects"
    real.mkdir(parents=True)
    monkeypatch.setenv("PROJECTS_DIR", str(real))
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)

    assert cli._background_runs_dir() == real.resolve() / "aido" / "runs"


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
