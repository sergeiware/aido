"""Tests for go graph configuration — complexity routing, gates, and unified GoConfig."""

import os
import textwrap

import pytest

from aido.go_config import (
    ComplexityLevel,
    ContextPaths,
    GateConfig,
    GateSettings,
    GoConfig,
    GoConfigValidationError,
    GoModelConfig,
    GoTimeoutConfig,
    ImplementInput,
    ImplementOutput,
    PlanOutput,
    ResearchInput,
    ResearchOutput,
    ReviewOutput,
    VerificationConfig,
    VerifyOutput,
    WatchdogConfig,
    classify_complexity,
    load_go_config,
)


class TestClassifyComplexity:
    """Tests for heuristic complexity classification."""

    def test_refactor_keyword_is_complex(self):
        assert classify_complexity("Refactor the auth middleware") == ComplexityLevel.COMPLEX

    def test_migrate_keyword_is_complex(self):
        assert (
            classify_complexity("Migrate database from SQLite to Postgres")
            == ComplexityLevel.COMPLEX
        )

    def test_multi_module_is_complex(self):
        assert (
            classify_complexity("Cross-module changes to event system") == ComplexityLevel.COMPLEX
        )

    def test_architecture_is_complex(self):
        assert (
            classify_complexity("Redesign the architecture of the renderer")
            == ComplexityLevel.COMPLEX
        )

    def test_typo_is_simple(self):
        assert classify_complexity("Fix typo in README") == ComplexityLevel.SIMPLE

    def test_rename_is_simple(self):
        assert classify_complexity("Rename variable in single file") == ComplexityLevel.SIMPLE

    def test_bump_version_is_simple(self):
        assert classify_complexity("Bump version to 0.5.0") == ComplexityLevel.SIMPLE

    def test_ambiguous_defaults_to_medium(self):
        assert classify_complexity("Add pagination to the API") == ComplexityLevel.MEDIUM

    def test_high_ac_count_is_complex(self):
        assert classify_complexity("Add feature X", ac_count=5) == ComplexityLevel.COMPLEX

    def test_medium_ac_count(self):
        assert classify_complexity("Add feature X", ac_count=2) == ComplexityLevel.MEDIUM

    def test_single_file_hint_is_simple(self):
        assert classify_complexity("Add feature X", file_hint=1) == ComplexityLevel.SIMPLE

    def test_many_files_hint_is_complex(self):
        assert classify_complexity("Add feature X", file_hint=6) == ComplexityLevel.COMPLEX

    def test_keyword_overrides_ac_count(self):
        """Complex keywords win even with low AC count."""
        assert classify_complexity("Refactor the module", ac_count=1) == ComplexityLevel.COMPLEX

    def test_simple_keyword_overrides_file_hint(self):
        """Simple keywords win even with high file hint."""
        assert classify_complexity("Fix typo in docs", file_hint=3) == ComplexityLevel.SIMPLE

    def test_empty_description_is_medium(self):
        assert classify_complexity("") == ComplexityLevel.MEDIUM

    def test_case_insensitive(self):
        assert classify_complexity("MIGRATE the database") == ComplexityLevel.COMPLEX
        assert classify_complexity("Fix TYPO") == ComplexityLevel.SIMPLE


class TestGateConfig:
    """Tests for gate configuration loading and behavior."""

    def test_default_config_all_gates_enabled(self):
        config = GateConfig(
            gates={"plan": GateSettings(), "uat": GateSettings()},
            run_mode="interactive",
        )
        assert config.should_interrupt("plan") is True
        assert config.should_interrupt("uat") is True

    def test_disabled_gate(self):
        config = GateConfig(
            gates={"plan": GateSettings(enabled=False)},
            run_mode="interactive",
        )
        assert config.should_interrupt("plan") is False

    def test_skip_in_mode(self):
        config = GateConfig(
            gates={"plan": GateSettings(skip_in=["ci", "smoke"])},
            run_mode="ci",
        )
        assert config.should_interrupt("plan") is False

    def test_skip_for_complexity(self):
        config = GateConfig(
            gates={"plan": GateSettings(skip_for=["simple"])},
            run_mode="interactive",
        )
        assert config.should_interrupt("plan", complexity="simple") is False
        assert config.should_interrupt("plan", complexity="medium") is True
        assert config.should_interrupt("plan", complexity="complex") is True

    def test_unknown_gate_defaults_to_interrupt(self):
        config = GateConfig(gates={}, run_mode="interactive")
        assert config.should_interrupt("unknown_gate") is True

    def test_interactive_mode_all_gates_fire(self):
        config = GateConfig(
            gates={
                "plan": GateSettings(skip_for=["simple"]),
                "uat": GateSettings(),
            },
            run_mode="interactive",
        )
        assert config.should_interrupt("plan", complexity="medium") is True
        assert config.should_interrupt("uat") is True

    def test_smoke_mode_no_gates(self):
        config = GateConfig(
            gates={
                "plan": GateSettings(skip_in=["smoke"]),
                "uat": GateSettings(skip_in=["smoke"]),
            },
            run_mode="smoke",
        )
        assert config.should_interrupt("plan") is False
        assert config.should_interrupt("uat") is False

    def test_from_yaml_loads_real_config(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "go_gates.yaml",
        )
        if not os.path.exists(config_path):
            pytest.skip("go_gates.yaml not found")

        config = GateConfig.from_yaml(config_path, "interactive")
        assert "plan" in config.gates
        assert "uat" in config.gates
        # Plan should skip for simple in interactive
        assert config.should_interrupt("plan", complexity="simple") is False
        assert config.should_interrupt("plan", complexity="complex") is True

    def test_from_yaml_ci_mode(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "go_gates.yaml",
        )
        if not os.path.exists(config_path):
            pytest.skip("go_gates.yaml not found")

        config = GateConfig.from_yaml(config_path, "ci")
        assert config.should_interrupt("plan") is False
        assert config.should_interrupt("uat") is False

    def test_from_yaml_missing_file_returns_defaults(self):
        config = GateConfig.from_yaml("/nonexistent/path.yaml", "interactive")
        assert config.run_mode == "interactive"
        assert config.gates == {}


class TestStateContracts:
    """Tests for state contract dataclasses — serialization roundtrip."""

    def test_research_input_roundtrip(self):
        inp = ResearchInput(query="test query", jira_description="desc", depth="deep")
        from dataclasses import asdict

        d = asdict(inp)
        restored = ResearchInput(**d)
        assert restored.query == "test query"
        assert restored.depth == "deep"

    def test_research_output_roundtrip(self):
        out = ResearchOutput(
            findings="found stuff",
            relevant_files=["a.rs", "b.rs"],
            constraints=["must not break X"],
        )
        from dataclasses import asdict

        d = asdict(out)
        restored = ResearchOutput(**d)
        assert restored.relevant_files == ["a.rs", "b.rs"]

    def test_plan_output_roundtrip(self):
        out = PlanOutput(
            targets=[{"file": "a.rs", "symbol": "fn_a", "intent": "add feature"}],
            test_specs=["test fn_a returns 42"],
            intent_summary="Add feature A",
            negative_knowledge="Tried approach B, rejected because...",
        )
        from dataclasses import asdict

        d = asdict(out)
        restored = PlanOutput(**d)
        assert len(restored.targets) == 1
        assert len(restored.test_specs) == 1
        assert restored.negative_knowledge != ""

    def test_implement_output_roundtrip(self):
        out = ImplementOutput(
            changed_files=["a.rs"],
            git_diff="--- a/a.rs\n+++ b/a.rs",
            inner_tool_results={"cargo_check": "pass"},
            test_pass=True,
        )
        from dataclasses import asdict

        d = asdict(out)
        restored = ImplementOutput(**d)
        assert restored.test_pass is True

    def test_verify_output_roundtrip(self):
        out = VerifyOutput(
            build_pass=True,
            test_pass=False,
            errors=[{"file": "a.rs", "line": 10, "message": "unused var"}],
        )
        from dataclasses import asdict

        d = asdict(out)
        restored = VerifyOutput(**d)
        assert restored.build_pass is True
        assert restored.test_pass is False
        assert len(restored.errors) == 1

    def test_review_output_roundtrip(self):
        out = ReviewOutput(
            approved=False,
            findings=[{"file": "a.rs", "line": 5, "issue": "missing error handling"}],
            summary="Needs error handling",
        )
        from dataclasses import asdict

        d = asdict(out)
        restored = ReviewOutput(**d)
        assert restored.approved is False
        assert len(restored.findings) == 1

    def test_implement_input_with_review_feedback(self):
        inp = ImplementInput(
            plan=PlanOutput(targets=[{"file": "a.rs"}]),
            jira_context="HEG-100: Add feature",
            review_feedback="Missing error handling on line 42",
        )
        assert inp.review_feedback != ""
        assert inp.plan.targets[0]["file"] == "a.rs"

    def test_defaults_are_safe(self):
        """All contracts should have safe defaults (empty strings, empty lists)."""
        assert ResearchInput(query="q").jira_description == ""
        assert ResearchOutput().findings == ""
        assert PlanOutput().targets == []
        assert ImplementOutput().changed_files == []
        assert VerifyOutput().errors == []
        assert ReviewOutput().findings == []


# --- GoConfig unified config tests ---


class TestGoConfigDefaults:
    """GoConfig dataclass defaults are safe and sensible."""

    def test_default_construction(self):
        cfg = GoConfig()
        assert cfg.gates.run_mode == "interactive"
        assert cfg.models.research == ["opus", "sonnet"]
        assert cfg.timeouts.total_s == 3600
        assert cfg.verification.inner_tools is True
        assert cfg.retry.max_implement_review_cycles == 3
        assert cfg.reflection.l3_max_per_run == 8
        assert cfg.phase_triage.enabled is True
        assert cfg.watchdog.interactive_s == 3600

    def test_context_paths_defaults(self):
        ctx = ContextPaths()
        assert ctx.brief == "docs/brief.md"
        assert ctx.architecture == "docs/designs/architecture.md"
        assert ctx.roadmap == "docs/roadmap/archive/master-roadmap.DO-NOT-EDIT.md"

    def test_model_config_defaults(self):
        models = GoModelConfig()
        assert models.implement == ["opus", "sonnet"]
        assert models.review == ["sonnet", "haiku"]
        assert models.triage == ["haiku", "sonnet"]

    def test_timeout_config_defaults(self):
        t = GoTimeoutConfig()
        assert t.research_s == 300
        assert t.implement_s == 600

    def test_verification_config_defaults(self):
        v = VerificationConfig()
        assert v.outer_build is True
        assert v.outer_tests is True

    def test_watchdog_defaults(self):
        w = WatchdogConfig()
        assert w.ci_s == 1800
        assert w.yolo_s == 3600


class TestGoConfigSerialization:
    """GoConfig round-trips through dict serialization."""

    def test_to_dict_and_from_dict(self):
        cfg = GoConfig()
        cfg.models.research = ["sonnet"]
        cfg.timeouts.total_s = 1800
        d = cfg.to_dict()
        restored = GoConfig.from_dict(d)
        assert restored.models.research == ["sonnet"]
        assert restored.timeouts.total_s == 1800

    def test_from_dict_missing_keys_use_defaults(self):
        restored = GoConfig.from_dict({"models": {"research": ["haiku"]}})
        assert restored.models.research == ["haiku"]
        assert restored.models.implement == ["opus", "sonnet"]  # default
        assert restored.timeouts.total_s == 3600  # default


class TestLoadGoConfig:
    """YAML loading for GoConfig."""

    def test_load_from_yaml(self, tmp_path):
        config_yaml = textwrap.dedent("""\
            context:
              brief: custom/brief.md
              architecture: custom/arch.md

            gates:
              plan:
                enabled: true
                skip_for: [simple]
                skip_in: [ci]
              uat:
                enabled: false

            models:
              research: [sonnet]
              implement: [opus]

            timeouts:
              total_s: 1800
              implement_s: 900

            verification:
              outer_build: false

            retry:
              max_implement_review_cycles: 5

            reflection:
              l3_max_per_run: 4

            phase_triage:
              score_threshold: 3

            watchdog:
              interactive_s: 7200
        """)
        config_file = tmp_path / "go_test.yaml"
        config_file.write_text(config_yaml)

        cfg = load_go_config(str(config_file))
        assert cfg.context.brief == "custom/brief.md"
        assert cfg.context.architecture == "custom/arch.md"
        assert (
            cfg.context.roadmap == "docs/roadmap/archive/master-roadmap.DO-NOT-EDIT.md"
        )  # default
        assert cfg.gates.gates["plan"].skip_in == ["ci"]
        assert cfg.gates.gates["uat"].enabled is False
        assert cfg.models.research == ["sonnet"]
        assert cfg.models.implement == ["opus"]
        assert cfg.models.review == ["sonnet", "haiku"]  # default
        assert cfg.timeouts.total_s == 1800
        assert cfg.timeouts.implement_s == 900
        assert cfg.timeouts.research_s == 300  # default
        assert cfg.verification.outer_build is False
        assert cfg.retry.max_implement_review_cycles == 5
        assert cfg.reflection.l3_max_per_run == 4
        assert cfg.phase_triage.score_threshold == 3
        assert cfg.watchdog.interactive_s == 7200

    def test_load_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_go_config("/nonexistent/go_config.yaml")

    def test_load_none_returns_defaults(self):
        cfg = load_go_config(None)
        assert cfg.models.research == ["opus", "sonnet"]
        assert cfg.timeouts.total_s == 3600

    def test_load_empty_yaml_returns_defaults(self, tmp_path):
        config_file = tmp_path / "empty.yaml"
        config_file.write_text("")
        cfg = load_go_config(str(config_file))
        assert cfg.models.research == ["opus", "sonnet"]

    def test_load_partial_yaml_merges_with_defaults(self, tmp_path):
        config_file = tmp_path / "partial.yaml"
        config_file.write_text("timeouts:\n  total_s: 999\n")
        cfg = load_go_config(str(config_file))
        assert cfg.timeouts.total_s == 999
        assert cfg.timeouts.research_s == 300  # default preserved

    def test_load_with_run_mode_applies_to_gates(self, tmp_path):
        config_yaml = textwrap.dedent("""\
            gates:
              plan:
                enabled: true
                skip_in: [ci]

            modes:
              yolo:
                gates:
                  plan:
                    enabled: false
        """)
        config_file = tmp_path / "go_modes.yaml"
        config_file.write_text(config_yaml)
        cfg = load_go_config(str(config_file), run_mode="yolo")
        assert cfg.gates.should_interrupt("plan") is False

    def test_load_real_go_default_config(self):
        """Load the actual configs/go_default.yaml if it exists."""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "configs",
            "go_default.yaml",
        )
        if not os.path.exists(config_path):
            pytest.skip("go_default.yaml not yet created")
        cfg = load_go_config(config_path)
        assert cfg.gates.gates.get("plan") is not None
        assert cfg.gates.gates.get("uat") is not None


class TestGoConfigValidation:
    """Validation catches contradictory settings."""

    def test_zero_total_timeout_with_watchdog_warns(self, tmp_path):
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("timeouts:\n  total_s: 0\n")
        # Should load without error — zero means no limit
        cfg = load_go_config(str(config_file))
        assert cfg.timeouts.total_s == 0

    def test_negative_retry_cycles_raises(self, tmp_path):
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("retry:\n  max_implement_review_cycles: -1\n")
        with pytest.raises(GoConfigValidationError):
            load_go_config(str(config_file))

    def test_empty_model_list_raises(self, tmp_path):
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("models:\n  implement: []\n")
        with pytest.raises(GoConfigValidationError):
            load_go_config(str(config_file))
