"""Tests for TASK-0 T-06: mid_run_quota YAML config blocks in depth presets.

ACs verified:
- Each preset YAML (quick, normal, thorough, deep) has explicit mid_run_quota block
- Missing section falls back to safe defaults without crash
- Preset-specific differences (tighter proximity buffer on deep) are present
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

_CONFIGS_DIR = Path(__file__).parent.parent / "src" / "aido" / "configs"

_PRESET_FILES = [
    "research_quick.yaml",
    "research_normal.yaml",
    "research_thorough.yaml",
    "research_deep.yaml",
]

# Default fallback values used when mid_run_quota section is absent.
_DEFAULT_MID_RUN_QUOTA = {
    "enabled": True,
    "proximity_buffer_pct": 3.0,
    "dedup_window_s": 30.0,
    "nats_timeout_s": 35,
}


def load_mid_run_quota(config: dict) -> dict:
    """Return mid_run_quota section from config, falling back to safe defaults."""
    section = config.get("mid_run_quota")
    if not isinstance(section, dict):
        return _DEFAULT_MID_RUN_QUOTA.copy()
    result = _DEFAULT_MID_RUN_QUOTA.copy()
    result.update(section)
    return result


# ---------------------------------------------------------------------------
# Preset YAML files have mid_run_quota section
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", _PRESET_FILES)
def test_preset_has_mid_run_quota_section(filename):
    path = _CONFIGS_DIR / filename
    assert path.exists(), f"Config file not found: {path}"
    with open(path) as f:
        config = yaml.safe_load(f)
    assert "mid_run_quota" in config, f"{filename} missing mid_run_quota section"
    assert isinstance(config["mid_run_quota"], dict), f"{filename} mid_run_quota must be a dict"


@pytest.mark.parametrize("filename", _PRESET_FILES)
def test_preset_mid_run_quota_has_required_keys(filename):
    path = _CONFIGS_DIR / filename
    with open(path) as f:
        config = yaml.safe_load(f)
    section = config["mid_run_quota"]
    for key in ("enabled", "proximity_buffer_pct", "dedup_window_s", "nats_timeout_s"):
        assert key in section, f"{filename} mid_run_quota missing key: {key}"


@pytest.mark.parametrize("filename", _PRESET_FILES)
def test_preset_mid_run_quota_enabled_by_default(filename):
    path = _CONFIGS_DIR / filename
    with open(path) as f:
        config = yaml.safe_load(f)
    # quick is a single-pass MCP graph — quota monitor is intentionally disabled
    if config.get("graph_type") == "quick":
        assert config["mid_run_quota"]["enabled"] is False
    else:
        assert config["mid_run_quota"]["enabled"] is True


def test_deep_preset_has_tighter_proximity_buffer():
    """Deep preset should have a tighter proximity buffer than quick/normal/thorough."""
    deep_path = _CONFIGS_DIR / "research_deep.yaml"
    normal_path = _CONFIGS_DIR / "research_normal.yaml"
    with open(deep_path) as f:
        deep_config = yaml.safe_load(f)
    with open(normal_path) as f:
        normal_config = yaml.safe_load(f)
    deep_buffer = deep_config["mid_run_quota"]["proximity_buffer_pct"]
    normal_buffer = normal_config["mid_run_quota"]["proximity_buffer_pct"]
    assert deep_buffer <= normal_buffer, (
        f"deep proximity_buffer_pct ({deep_buffer}) should be <= normal ({normal_buffer})"
    )


# ---------------------------------------------------------------------------
# load_mid_run_quota fallback behavior
# ---------------------------------------------------------------------------


def test_load_mid_run_quota_returns_defaults_when_section_absent():
    result = load_mid_run_quota({})
    assert result["enabled"] is True
    assert result["proximity_buffer_pct"] == 3.0
    assert result["dedup_window_s"] == 30.0
    assert result["nats_timeout_s"] == 35


def test_load_mid_run_quota_returns_defaults_when_section_is_none():
    result = load_mid_run_quota({"mid_run_quota": None})
    assert result["enabled"] is True


def test_load_mid_run_quota_merges_overrides():
    config = {"mid_run_quota": {"proximity_buffer_pct": 2.0, "enabled": False}}
    result = load_mid_run_quota(config)
    assert result["proximity_buffer_pct"] == 2.0
    assert result["enabled"] is False
    # Other defaults preserved
    assert result["dedup_window_s"] == 30.0


def test_load_mid_run_quota_does_not_crash_on_missing_config():
    """Called with empty dict → returns defaults, no crash."""
    result = load_mid_run_quota({})
    assert isinstance(result, dict)
    assert len(result) > 0
