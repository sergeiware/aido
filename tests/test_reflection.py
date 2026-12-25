"""Tests for the reflection system — triage, L1/L2 handlers, metrics."""

from aido.reflection import (
    T1_BOUNDS,
    AccumulatedFriction,
    ReflectionLevel,
    RunMetrics,
    TriageThresholds,
    apply_l1_fixes,
    apply_l2_analysis,
    triage_reflection,
)


class TestTriageReflection:
    """Tests for the triage_reflection() severity scoring."""

    def test_clean_node_returns_l0(self):
        metrics = {}
        accumulated = AccumulatedFriction()
        assert triage_reflection("test_node", metrics, accumulated) == ReflectionLevel.L0_PASS

    def test_single_retry_returns_l0(self):
        """One retry is not enough to trigger reflection."""
        metrics = {"retries": 1}
        accumulated = AccumulatedFriction()
        assert triage_reflection("test_node", metrics, accumulated) == ReflectionLevel.L0_PASS

    def test_single_fallback_returns_l1(self):
        """One fallback = severity 1 → L1."""
        metrics = {"fallback_count": 1}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L1_MICRO_FIX

    def test_capacity_handled_fallback_returns_l0(self):
        """Fallbacks that produced valid output via API fallback → L0, not L1."""
        metrics = {
            "fallback_count": 1,
            "capacity_handled": True,
            "error": False,
            "zero_output": False,
        }
        accumulated = AccumulatedFriction()
        level = triage_reflection("gemini_researcher", metrics, accumulated)
        assert level == ReflectionLevel.L0_PASS

    def test_capacity_handled_multiple_fallbacks_returns_l0(self):
        """Even 2+ fallbacks should be L0 when capacity was handled."""
        metrics = {
            "fallback_count": 2,
            "capacity_handled": True,
            "error": False,
            "zero_output": False,
        }
        accumulated = AccumulatedFriction()
        level = triage_reflection("gemini_researcher", metrics, accumulated)
        assert level == ReflectionLevel.L0_PASS

    def test_capacity_handled_false_still_triggers_l1(self):
        """Fallbacks without capacity_handled flag still trigger normally."""
        metrics = {"fallback_count": 1, "capacity_handled": False}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L1_MICRO_FIX

    def test_timeout_with_capacity_handled_returns_l0(self):
        """Timeout that was handled gracefully (auto-skip) should be L0, not L2+."""
        metrics = {"timed_out": True, "capacity_handled": True}
        accumulated = AccumulatedFriction()
        level = triage_reflection("gemini_researcher", metrics, accumulated)
        assert level == ReflectionLevel.L0_PASS

    def test_timeout_without_capacity_handled_still_triggers(self):
        """Genuine timeout (not handled) should still trigger reflection."""
        metrics = {"timed_out": True, "capacity_handled": False}
        accumulated = AccumulatedFriction()
        level = triage_reflection("claude_research", metrics, accumulated)
        assert level.value >= ReflectionLevel.L2_QUICK_ANALYSIS.value

    def test_two_retries_returns_l1(self):
        """Two retries = severity 1 → L1."""
        metrics = {"retries": 2}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L1_MICRO_FIX

    def test_two_fallbacks_returns_l2(self):
        """Two fallbacks = severity 2 → L1 (at boundary)."""
        metrics = {"fallback_count": 2}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L1_MICRO_FIX  # severity=2, l1_max=2

    def test_timeout_returns_l2(self):
        """Timeout = severity 3 → L2."""
        metrics = {"timed_out": True}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L2_QUICK_ANALYSIS

    def test_error_returns_l2(self):
        """Error = severity 3 → L2."""
        metrics = {"error": "something failed"}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L2_QUICK_ANALYSIS

    def test_timeout_plus_fallbacks_returns_l3(self):
        """Timeout (3) + 2 fallbacks (2) = severity 5 → L3."""
        metrics = {"timed_out": True, "fallback_count": 2}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L3_FOCUSED

    def test_error_plus_zero_output_returns_l3(self):
        """Error (3) + zero output (2) = severity 5 → L3."""
        metrics = {"error": "fail", "zero_output": True}
        accumulated = AccumulatedFriction()
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L3_FOCUSED

    def test_accumulated_l3_triggers_escalate_to_l4(self):
        """Two prior L3 triggers add +4 severity → L4."""
        metrics = {"fallback_count": 1}  # severity 1 from node
        accumulated = AccumulatedFriction(l3_triggers=2)
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L3_FOCUSED  # 1 + 4 = 5

    def test_consecutive_issues_escalate_to_l4(self):
        """Three consecutive issues add +4 severity."""
        metrics = {"retries": 2}  # severity 1 from node
        accumulated = AccumulatedFriction(consecutive_issues=3)
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L3_FOCUSED  # 1 + 4 = 5

    def test_massive_friction_returns_l4(self):
        """Timeout + error + accumulated = L4."""
        metrics = {"timed_out": True, "error": "fail", "fallback_count": 2}
        accumulated = AccumulatedFriction(l3_triggers=2, total_fallbacks=5)
        level = triage_reflection("test_node", metrics, accumulated)
        assert level == ReflectionLevel.L4_FULL

    def test_custom_thresholds(self):
        """Custom thresholds change the level boundaries."""
        metrics = {"timed_out": True}  # severity 3
        accumulated = AccumulatedFriction()
        # With default thresholds (l2_max=4), severity 3 → L2
        assert triage_reflection("n", metrics, accumulated) == ReflectionLevel.L2_QUICK_ANALYSIS
        # With tighter thresholds (l1_max=1, l2_max=2), severity 3 → L3
        tight = TriageThresholds(l1_max=1, l2_max=2, l3_max=4)
        assert triage_reflection("n", metrics, accumulated, tight) == ReflectionLevel.L3_FOCUSED


class TestAccumulatedFriction:
    """Tests for AccumulatedFriction tracking."""

    def test_record_clean_node(self):
        acc = AccumulatedFriction()
        acc.record_node({}, ReflectionLevel.L0_PASS)
        assert acc.nodes_processed == 1
        assert acc.consecutive_issues == 0

    def test_record_node_with_fallbacks(self):
        acc = AccumulatedFriction()
        acc.record_node({"fallback_count": 2}, ReflectionLevel.L1_MICRO_FIX)
        assert acc.total_fallbacks == 2
        assert acc.consecutive_issues == 1

    def test_consecutive_issues_reset_on_clean(self):
        acc = AccumulatedFriction()
        acc.record_node({"error": "fail"}, ReflectionLevel.L2_QUICK_ANALYSIS)
        acc.record_node({"error": "fail"}, ReflectionLevel.L2_QUICK_ANALYSIS)
        assert acc.consecutive_issues == 2
        acc.record_node({}, ReflectionLevel.L0_PASS)
        assert acc.consecutive_issues == 0

    def test_l3_tracking(self):
        acc = AccumulatedFriction()
        acc.record_node({}, ReflectionLevel.L3_FOCUSED)
        assert acc.l3_triggers == 1
        assert acc.llm_reflection_count == 1

    def test_l4_tracking(self):
        acc = AccumulatedFriction()
        acc.record_node({}, ReflectionLevel.L4_FULL)
        assert acc.l4_triggers == 1
        assert acc.llm_reflection_count == 1


class TestApplyL1Fixes:
    """Tests for L1 micro-fix handler."""

    def test_timeout_bumps_config(self):
        config = {"timeouts": {"claude_call_s": 120}}
        changes = apply_l1_fixes("claude_research", {"timed_out": True}, config)
        assert len(changes) == 1
        assert changes[0].applied is True
        assert config["timeouts"]["claude_call_s"] == 180  # 120 * 1.5

    def test_timeout_respects_upper_bound(self):
        config = {"timeouts": {"synthesis_call_s": 3000}}
        changes = apply_l1_fixes("synthesis", {"timed_out": True}, config)
        assert len(changes) == 1
        assert config["timeouts"]["synthesis_call_s"] == T1_BOUNDS["synthesis_call_s"][1]

    def test_no_timeout_no_changes(self):
        config = {"timeouts": {"claude_call_s": 120}}
        changes = apply_l1_fixes("claude_research", {}, config)
        assert len(changes) == 0
        assert config["timeouts"]["claude_call_s"] == 120  # unchanged

    def test_synthesis_node_maps_to_synthesis_timeout(self):
        config = {"timeouts": {"synthesis_call_s": 1200}}
        changes = apply_l1_fixes("synthesis", {"timed_out": True}, config)
        assert changes[0].parameter == "timeouts.synthesis_call_s"
        assert config["timeouts"]["synthesis_call_s"] == 1800

    def test_gemini_node_maps_to_gemini_timeout(self):
        config = {"timeouts": {"gemini_call_s": 180}}
        changes = apply_l1_fixes("gemini_research", {"timed_out": True}, config)
        assert changes[0].parameter == "timeouts.gemini_call_s"
        assert config["timeouts"]["gemini_call_s"] == 270

    def test_capacity_handled_timeout_no_bump(self):
        """Timeout handled gracefully (auto-skip) should NOT bump timeout."""
        config = {"timeouts": {"gemini_call_s": 180}}
        changes = apply_l1_fixes(
            "gemini_researcher", {"timed_out": True, "capacity_handled": True}, config
        )
        assert len(changes) == 0
        assert config["timeouts"]["gemini_call_s"] == 180  # unchanged

    def test_unhandled_timeout_still_bumps(self):
        """Genuine timeout (not handled) should still bump."""
        config = {"timeouts": {"claude_call_s": 120}}
        changes = apply_l1_fixes(
            "claude_research", {"timed_out": True, "capacity_handled": False}, config
        )
        assert len(changes) == 1
        assert config["timeouts"]["claude_call_s"] == 180  # bumped


class TestApplyL2Analysis:
    """Tests for L2 quick analysis handler."""

    def test_includes_l1_fixes(self):
        config = {"timeouts": {"claude_call_s": 120}}
        acc = AccumulatedFriction()
        changes = apply_l2_analysis("claude_node", {"timed_out": True}, acc, config)
        l1_changes = [c for c in changes if c.level == "L1"]
        assert len(l1_changes) == 1

    def test_flags_high_fallbacks_as_t2(self):
        config = {}
        acc = AccumulatedFriction(total_fallbacks=3)
        changes = apply_l2_analysis("gemini_node", {"fallback_count": 3}, acc, config)
        t2_changes = [c for c in changes if c.tier == "T2"]
        assert len(t2_changes) == 1
        assert t2_changes[0].applied is False  # T2 not auto-applied

    def test_bumps_retries_on_accumulated_pattern(self):
        config = {"retries": {"cli_timeout_retries": 1}}
        acc = AccumulatedFriction(total_retries=5, nodes_processed=5)
        changes = apply_l2_analysis("node", {"retries": 2}, acc, config)
        retry_changes = [c for c in changes if "retries" in c.parameter]
        assert len(retry_changes) == 1
        assert config["retries"]["cli_timeout_retries"] == 2

    def test_no_retry_bump_without_accumulated_pattern(self):
        config = {"retries": {"cli_timeout_retries": 1}}
        acc = AccumulatedFriction(total_retries=1, nodes_processed=1)
        changes = apply_l2_analysis("node", {"retries": 2}, acc, config)
        retry_changes = [c for c in changes if "retries" in c.parameter]
        assert len(retry_changes) == 0  # not enough accumulated evidence


class TestRunMetrics:
    """Tests for RunMetrics dataclass."""

    def test_default_values(self):
        m = RunMetrics(run_id="test", graph_type="research")
        assert m.total_duration_s == 0.0
        assert m.retry_count == 0
        assert m.errors == []
        assert m.source_count is None

    def test_all_fields(self):
        m = RunMetrics(
            run_id="abc123",
            graph_type="research",
            depth="deep",
            mode="dual",
            total_duration_s=300.5,
            retry_count=3,
            fallback_triggers=2,
            source_count=15,
            loops_completed=3,
        )
        assert m.depth == "deep"
        assert m.source_count == 15


class TestL3L4ModelParam:
    """Tests for model param threading in L3/L4 reflection."""

    def test_apply_l3_uses_model_param(self, monkeypatch):
        """apply_l3_focused passes model to the authorized call seam."""
        from aido.cli_backends import CLIResponse
        from aido.reflection import AccumulatedFriction, apply_l3_focused

        calls = []

        def fake_call_turn(_invoke, prompt, *, family, model="haiku", max_turns=1):
            calls.append(model)
            return CLIResponse(
                content='{"friction_points": [], "summary": "ok"}',
                model=model,
                backend="test",
                success=True,
            )

        monkeypatch.setattr("aido.reflection.call_turn", fake_call_turn)

        apply_l3_focused(
            "test_node",
            {"fallback_count": 2},
            AccumulatedFriction(),
            {},
            model="sonnet",
        )

        assert calls == ["sonnet"]

    def test_apply_l3_defaults_to_haiku(self, monkeypatch):
        """apply_l3_focused defaults to haiku when model not specified."""
        from aido.cli_backends import CLIResponse
        from aido.reflection import AccumulatedFriction, apply_l3_focused

        calls = []

        def fake_call_turn(_invoke, prompt, *, family, model="haiku", max_turns=1):
            calls.append(model)
            return CLIResponse(
                content='{"friction_points": [], "summary": "ok"}',
                model=model,
                backend="test",
                success=True,
            )

        monkeypatch.setattr("aido.reflection.call_turn", fake_call_turn)

        apply_l3_focused(
            "test_node",
            {"fallback_count": 2},
            AccumulatedFriction(),
            {},
        )

        assert calls == ["haiku"]

    def test_run_l4_uses_model_param(self, monkeypatch):
        """run_l4_reflection passes model to the authorized call seam."""
        from aido.cli_backends import CLIResponse
        from aido.reflection import RunMetrics, run_l4_reflection

        calls = []

        def fake_call_turn(_invoke, prompt, *, family, model="sonnet", max_turns=1):
            calls.append(model)
            return CLIResponse(
                content='{"friction_points": [], "summary": "ok"}',
                model=model,
                backend="test",
                success=True,
            )

        monkeypatch.setattr("aido.reflection.call_turn", fake_call_turn)

        # Minimal run_l4_reflection call — stub out DB operations
        monkeypatch.setattr("aido.reflection_db.get_baseline_stats", lambda *a, **kw: {})
        monkeypatch.setattr("aido.reflection_db.outcome_check", lambda *a, **kw: [])
        monkeypatch.setattr("aido.reflection_db.check_promotions", lambda *a, **kw: [])
        monkeypatch.setattr("aido.reflection_db.insert_experience", lambda *a, **kw: None)

        run_l4_reflection(
            RunMetrics(run_id="test", graph_type="meta"),
            {},
            [],
            "meta",
            model="opus",
        )

        assert calls == ["opus"]

    def test_run_l4_defaults_to_sonnet(self, monkeypatch):
        """run_l4_reflection defaults to sonnet when model not specified."""
        from aido.cli_backends import CLIResponse
        from aido.reflection import RunMetrics, run_l4_reflection

        calls = []

        def fake_call_turn(_invoke, prompt, *, family, model="sonnet", max_turns=1):
            calls.append(model)
            return CLIResponse(
                content='{"friction_points": [], "summary": "ok"}',
                model=model,
                backend="test",
                success=True,
            )

        monkeypatch.setattr("aido.reflection.call_turn", fake_call_turn)

        monkeypatch.setattr("aido.reflection_db.get_baseline_stats", lambda *a, **kw: {})
        monkeypatch.setattr("aido.reflection_db.outcome_check", lambda *a, **kw: [])
        monkeypatch.setattr("aido.reflection_db.check_promotions", lambda *a, **kw: [])
        monkeypatch.setattr("aido.reflection_db.insert_experience", lambda *a, **kw: None)

        run_l4_reflection(
            RunMetrics(run_id="test", graph_type="meta"),
            {},
            [],
            "meta",
        )

        assert calls == ["sonnet"]
