"""Tests for GraphConfig and _get_graph_config helper."""

from __future__ import annotations

from aido.graph_config import GraphConfig


class TestGraphConfig:
    """Unit tests for GraphConfig dataclass."""

    def test_default_config(self):
        cfg = GraphConfig()
        assert cfg.gemini_models == ["gemini-3-flash-low", "gemini-3-flash-medium"]
        assert cfg.gemini_timeout_s == 120
        assert cfg.claude_timeout_s == 120

    def test_from_dict(self):
        cfg = GraphConfig.from_dict({"gemini_models": ["gemini-2.5-flash"], "gemini_timeout_s": 60})
        assert cfg.gemini_models == ["gemini-2.5-flash"]
        assert cfg.gemini_timeout_s == 60
        assert cfg.claude_timeout_s == 120  # default

    def test_from_dict_empty(self):
        cfg = GraphConfig.from_dict({})
        assert cfg.gemini_models == ["gemini-3-flash-low", "gemini-3-flash-medium"]

    def test_from_dict_none(self):
        cfg = GraphConfig.from_dict(None)
        assert cfg.gemini_timeout_s == 120

    def test_to_dict_roundtrip(self):
        cfg = GraphConfig(gemini_models=["test"], gemini_timeout_s=30, claude_timeout_s=45)
        d = cfg.to_dict()
        cfg2 = GraphConfig.from_dict(d)
        assert cfg2.gemini_models == ["test"]
        assert cfg2.gemini_timeout_s == 30
        assert cfg2.claude_timeout_s == 45

    def test_from_yaml(self, tmp_path):
        p = tmp_path / "test.yaml"
        p.write_text("gemini_models: [gemini-2.5-flash]\ngemini_timeout_s: 60\n")
        cfg = GraphConfig.from_yaml(str(p))
        assert cfg.gemini_models == ["gemini-2.5-flash"]
        assert cfg.gemini_timeout_s == 60
        assert cfg.claude_timeout_s == 120  # default

    def test_from_yaml_empty(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text("")
        cfg = GraphConfig.from_yaml(str(p))
        assert cfg.gemini_models == ["gemini-3-flash-low", "gemini-3-flash-medium"]

    def test_default_does_not_share_list(self):
        """Ensure default_factory creates independent lists."""
        cfg1 = GraphConfig()
        cfg2 = GraphConfig()
        cfg1.gemini_models.append("extra")
        assert "extra" not in cfg2.gemini_models


class TestGetGraphConfig:
    """Tests for _get_graph_config helper in nodes/common.py."""

    def test_returns_default_when_state_empty(self):
        from aido.nodes.common import _get_graph_config

        cfg = _get_graph_config({})
        assert cfg.gemini_models == ["gemini-3-flash-low", "gemini-3-flash-medium"]

    def test_returns_config_from_state(self):
        from aido.nodes.common import _get_graph_config

        cfg = _get_graph_config(
            {"graph_config": {"gemini_models": ["test"], "gemini_timeout_s": 30}}
        )
        assert cfg.gemini_models == ["test"]
        assert cfg.gemini_timeout_s == 30

    def test_returns_default_when_graph_config_none(self):
        from aido.nodes.common import _get_graph_config

        cfg = _get_graph_config({"graph_config": None})
        assert cfg.gemini_timeout_s == 120
