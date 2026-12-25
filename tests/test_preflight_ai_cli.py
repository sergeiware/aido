"""Tests for ai-cli-utils preflight gate (T-03, TASK-0 D2).

Verifies:
- check_ai_cli_config() raises PreflightError when config absent
- check_ai_cli_config() succeeds when config present
- go_graph.preflight raises PreflightError when config absent
- Error message includes 'ai setup' remediation hint
"""

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

import aido
from aido.go_graph import PreflightError, check_ai_cli_config


@pytest.fixture(autouse=True)
def _stub_quota_platform_if_absent(monkeypatch):
    if importlib.util.find_spec("aido.quota_platform") is not None:
        return
    stub = types.ModuleType("aido.quota_platform")
    stub.get_quota_tiers = lambda force_refresh=False: ("NORMAL", "NORMAL")
    stub.is_quota_stale = lambda: False
    monkeypatch.setitem(sys.modules, "aido.quota_platform", stub)
    monkeypatch.setattr(aido, "quota_platform", stub, raising=False)


# ── check_ai_cli_config() ────────────────────────────────────────────────────


class TestCheckAiCliConfig:
    def test_raises_when_config_absent(self, tmp_path: Path) -> None:
        """PreflightError raised when ~/.config/ai-cli/config.toml does not exist."""
        absent = tmp_path / "no-such-file.toml"
        with patch("aido.go_graph._AI_CLI_CONFIG_PATH", str(absent)):
            with pytest.raises(PreflightError) as exc_info:
                check_ai_cli_config()
        assert "ai setup" in str(exc_info.value)
        assert "ai-cli-utils is not configured" in str(exc_info.value)

    def test_succeeds_when_config_present(self, tmp_path: Path) -> None:
        """No exception raised when ~/.config/ai-cli/config.toml exists."""
        config = tmp_path / "config.toml"
        config.write_text("[auth]\nkey = 'test'\n")
        with patch("aido.go_graph._AI_CLI_CONFIG_PATH", str(config)):
            check_ai_cli_config()  # must not raise

    def test_error_message_includes_remediation_hint(self, tmp_path: Path) -> None:
        """Error message tells user to run 'ai setup'."""
        absent = tmp_path / "absent.toml"
        with patch("aido.go_graph._AI_CLI_CONFIG_PATH", str(absent)):
            with pytest.raises(PreflightError, match=r"ai setup"):
                check_ai_cli_config()

    def test_preflight_error_is_runtime_error(self) -> None:
        """PreflightError is a RuntimeError subclass."""
        assert issubclass(PreflightError, RuntimeError)


# ── go_graph.preflight integration ──────────────────────────────────────────


class TestGoGraphPreflightAiCliGate:
    def test_preflight_raises_when_config_absent(self, tmp_path: Path) -> None:
        """go_graph.preflight raises PreflightError when ai-cli config is missing."""
        absent = tmp_path / "no-config.toml"
        from aido.go_graph import preflight

        with patch("aido.go_graph._AI_CLI_CONFIG_PATH", str(absent)):
            with pytest.raises(PreflightError):
                preflight({"config": {}})

    def test_preflight_proceeds_when_config_present(self, tmp_path: Path) -> None:
        """go_graph.preflight does not raise when ai-cli config is present."""
        config = tmp_path / "config.toml"
        config.write_text("[auth]\nkey = 'test'\n")

        from aido.go_graph import preflight

        with patch("aido.go_graph._AI_CLI_CONFIG_PATH", str(config)):
            with (
                patch("aido.go_graph._get_go_config") as mock_cfg,
                patch("aido.quota_platform.get_quota_tiers", return_value=("NORMAL", "NORMAL")),
            ):
                from aido.go_config import GoConfig

                mock_cfg.return_value = GoConfig()
                # Should not raise PreflightError
                result = preflight({"config": {}})
                assert isinstance(result, dict)
