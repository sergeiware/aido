"""Tests for TASK-0 config schema additions (T-08)."""

from aido.research_config import (
    BackendConfig,
    CitationValidationConfig,
    ResearchConfig,
    Stage2CriticsConfig,
    WebFetchConfig,
    load_research_config,
)


class TestBackendConfig:
    def test_default_backend_is_auto(self):
        cfg = BackendConfig()
        assert cfg.backend == "auto"
        assert cfg.api_key is None

    def test_custom_backend(self):
        cfg = BackendConfig(backend="api", api_key="sk-test")
        assert cfg.backend == "api"
        assert cfg.api_key == "sk-test"


class TestStage2CriticsConfig:
    def test_defaults(self):
        cfg = Stage2CriticsConfig()
        assert cfg.perspectives is True
        assert cfg.heterogeneous is False
        assert cfg.model == ["sonnet"]
        assert cfg.web_search is False
        assert cfg.max_searches_per_critic == 3
        assert "deep" in cfg.vantage_points
        assert "thorough" in cfg.vantage_points

    def test_deep_vantage_points_has_five(self):
        cfg = Stage2CriticsConfig()
        assert len(cfg.vantage_points["deep"]) == 5

    def test_thorough_vantage_points_has_three(self):
        cfg = Stage2CriticsConfig()
        assert len(cfg.vantage_points["thorough"]) == 3


class TestCitationValidationConfig:
    def test_defaults(self):
        cfg = CitationValidationConfig()
        assert cfg.enabled is False
        assert cfg.parallel_workers == 4
        assert cfg.minicheck_threshold_pass == 0.75
        assert cfg.minicheck_threshold_fail == 0.40

    def test_custom_thresholds(self):
        cfg = CitationValidationConfig(
            enabled=True, minicheck_threshold_pass=0.8, minicheck_threshold_fail=0.3
        )
        assert cfg.enabled is True
        assert cfg.minicheck_threshold_pass == 0.8


class TestWebFetchConfig:
    def test_default_extractor_list(self):
        cfg = WebFetchConfig()
        assert cfg.extractors == ["trafilatura", "markdownify"]

    def test_defaults(self):
        cfg = WebFetchConfig()
        assert cfg.timeout_s == 30
        assert cfg.max_body_bytes == 5_242_880
        assert cfg.max_extract_chars == 50_000
        assert cfg.trusted_domains == []


class TestResearchConfigNewFields:
    def test_new_fields_present_with_defaults(self):
        cfg = ResearchConfig()
        assert isinstance(cfg.backend, BackendConfig)
        assert isinstance(cfg.stage2_critics, Stage2CriticsConfig)
        assert isinstance(cfg.citation_validation, CitationValidationConfig)
        assert isinstance(cfg.web_fetch, WebFetchConfig)

    def test_to_dict_includes_new_fields(self):
        cfg = ResearchConfig()
        d = cfg.to_dict()
        assert "backend" in d
        assert "stage2_critics" in d
        assert "citation_validation" in d
        assert "web_fetch" in d

    def test_round_trip_serialization(self):
        original = ResearchConfig(
            backend=BackendConfig(backend="api", api_key="sk-test"),
            stage2_critics=Stage2CriticsConfig(
                perspectives=True, heterogeneous=False, web_search=True
            ),
            citation_validation=CitationValidationConfig(enabled=True),
            web_fetch=WebFetchConfig(timeout_s=60, max_extract_chars=30_000),
        )
        d = original.to_dict()
        restored = ResearchConfig.from_dict(d)
        assert restored.backend.backend == "api"
        assert restored.backend.api_key == "sk-test"
        assert restored.stage2_critics.perspectives is True
        assert restored.stage2_critics.heterogeneous is False
        assert restored.stage2_critics.web_search is True
        assert restored.citation_validation.enabled is True
        assert restored.web_fetch.timeout_s == 60
        assert restored.web_fetch.max_extract_chars == 30_000

    def test_from_dict_partial_yaml_uses_defaults(self):
        d = {"mode": "solo", "max_loops": 1}
        cfg = ResearchConfig.from_dict(d)
        assert cfg.backend.backend == "auto"
        assert cfg.stage2_critics.perspectives is True
        assert cfg.stage2_critics.heterogeneous is False
        assert cfg.citation_validation.enabled is False
        assert cfg.web_fetch.extractors == ["trafilatura", "markdownify"]

    def test_all_research_configs_load_with_new_fields(self, config_dir):
        """Every research YAML loads without error with new fields present."""
        import os

        for fname in os.listdir(config_dir):
            if fname.startswith("research_") and fname.endswith(".yaml"):
                cfg = load_research_config(os.path.join(config_dir, fname))
                assert isinstance(cfg.backend, BackendConfig), fname
                assert isinstance(cfg.stage2_critics, Stage2CriticsConfig), fname
                assert isinstance(cfg.citation_validation, CitationValidationConfig), fname
                assert isinstance(cfg.web_fetch, WebFetchConfig), fname
