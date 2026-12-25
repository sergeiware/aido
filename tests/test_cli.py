"""Tests for CLI argument parsing, _stream_graph resilience, and dep check."""

import argparse
import os
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.exc import OperationalError

from aido.aido_config import METERED_PROFILE
from aido.cli import (
    _check_deps_and_auto_update,
    _extract_stub_prompt,
    _register_stub_if_needed,
    _spawn_research_detached,
    _stream_graph,
    cmd_spend,
    cmd_spend_gemini,
    cmd_status,
    main,
)
from aido.store_backend import StoreUnavailable


class TestGeminiSecretProject:
    @pytest.mark.parametrize("project", ["env-project", None, ""])
    @pytest.mark.parametrize("config", ["env-config", None])
    def test_loads_keys_from_selected_project(self, tmp_path, monkeypatch, project, config):
        from aido.cli import _load_api_key_from_keychain

        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".aido").mkdir()
        monkeypatch.chdir(repo)
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(repo))
        monkeypatch.delenv("DOPPLER_PROJECT", raising=False)
        if project is not None:
            monkeypatch.setenv("DOPPLER_PROJECT", project)
        monkeypatch.delenv("DOPPLER_CONFIG", raising=False)
        if config is not None:
            monkeypatch.setenv("DOPPLER_CONFIG", config)
        # Change config between calls to verify it is read at call time.
        for configured in ("config-project", "updated-project"):
            (repo / ".aido/config.yaml").write_text(
                f"doppler_project: {configured}\ndoppler_config: {configured}-config\n"
            )
            monkeypatch.setenv("GEMINI_API_KEY", "")
            with patch(
                "subprocess.run", return_value=MagicMock(returncode=0, stdout="test-value")
            ) as run:
                _load_api_key_from_keychain()

            assert run.call_count == 1
            for call in run.call_args_list:
                command = call.args[0]
                assert command[0] == "doppler"
                assert command[command.index("--project") + 1] == (project or configured)
                assert command[command.index("--config") + 1] == (config or f"{configured}-config")
            assert os.environ["GEMINI_API_KEY"] == "test-value"

    @pytest.mark.parametrize("platform", ["linux", "darwin"])
    @pytest.mark.parametrize(
        "project, config", [(None, None), ("fixture-project", None), (None, "fixture-config")]
    )
    def test_unconfigured_doppler_is_skipped(
        self, tmp_path, monkeypatch, project, config, platform
    ):
        from aido.cli import _load_api_key_from_keychain

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("AIDO_PROJECT_ROOT", str(tmp_path / "repo"))
        monkeypatch.setenv("DOPPLER_PROJECT", project or "")
        monkeypatch.setenv("DOPPLER_CONFIG", config or "")
        monkeypatch.setattr("aido.cli.sys.platform", platform)
        monkeypatch.setenv("GEMINI_API_KEY", "")
        with (
            patch(
                "subprocess.run", return_value=MagicMock(returncode=0, stdout="test-value")
            ) as run,
            patch("aido.cli.log") as log,
        ):
            _load_api_key_from_keychain()

        log.debug.assert_called_once_with("cli", msg="Doppler lookup is not configured.")
        if platform == "darwin":
            assert run.call_count == 1
            assert all(call.args[0][0] == "security" for call in run.call_args_list)
            assert os.environ["GEMINI_API_KEY"] == "test-value"
        else:
            run.assert_not_called()

    def test_unavailable_api_reports_portable_configuration(self):
        from aido.cli import _check_gemini_api

        with (
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli_backends.check_gemini_api", return_value=(False, "unavailable")),
            patch("aido.cli.log") as log,
        ):
            assert not _check_gemini_api()
        messages = "\n".join(call.kwargs["msg"] for call in log.info.call_args_list)
        assert "DOPPLER_PROJECT" in messages
        assert "doppler_project" in messages
        assert ".aido/config.yaml" in messages
        assert "DOPPLER_CONFIG" in messages
        assert "doppler_config" in messages


class TestCmdStatusStoreAvailability:
    def test_reports_unreachable_run_status_store_distinctly(self):
        error = OperationalError("SELECT", {}, OSError("connection refused"))
        with (
            patch("aido.run_status_store.store_table", side_effect=error),
            patch("aido.cli.log") as mock_log,
        ):
            cmd_status(argparse.Namespace())

        mock_log.error.assert_called_once_with(
            "cli",
            msg="Unable to read active aido runs: the run-status store is unreachable.",
        )
        assert not any(
            call.kwargs.get("msg") == "No active aido runs."
            for call in mock_log.info.call_args_list
        )

    def test_reports_confirmed_empty_run_status_store_as_before(self):
        with (
            patch("aido.cli.read_all_status", return_value=[]),
            patch("aido.run_status_store.list_runs", return_value=[]),
            patch("aido.cli.log") as mock_log,
        ):
            cmd_status(argparse.Namespace())

        mock_log.info.assert_called_once_with("cli", msg="No active aido runs.")
        mock_log.error.assert_not_called()

    def test_reports_unreachable_initializing_run_lookup_distinctly(self):
        with (
            patch("aido.cli.read_all_status", return_value=[]),
            patch(
                "aido.run_status_store.list_runs",
                return_value=StoreUnavailable("run_status.list_runs"),
            ),
            patch("aido.cli.log") as mock_log,
        ):
            cmd_status(argparse.Namespace())

        mock_log.error.assert_called_once_with(
            "cli",
            msg="Unable to read active aido runs: the run-status store is unreachable.",
        )


class TestCLIParsing:
    """Test that CLI subcommands parse correctly."""

    def test_research_parses_query(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch("sys.argv", ["aido", "research", "how does X work"]):
                main()
            args = mock.call_args[0][0]
            assert args.prompt == "how does X work"
            assert args.jira is None

    def test_research_with_jira(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch("sys.argv", ["aido", "research", "topic", "--jira", "HEG-42"]):
                main()
            args = mock.call_args[0][0]
            assert args.jira == "HEG-42"

    def test_db_bootstrap_parses_and_dispatches(self):
        with patch("aido.cli.cmd_db_bootstrap") as mock:
            with patch("sys.argv", ["aido", "db", "bootstrap"]):
                main()
        mock.assert_called_once()

    def test_research_with_test_flag(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch("sys.argv", ["aido", "research", "topic", "--test"]):
                main()
            args = mock.call_args[0][0]
            assert args.test is True

    def test_research_without_test_flag(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch("sys.argv", ["aido", "research", "topic"]):
                main()
            args = mock.call_args[0][0]
            assert args.test is False

    def test_research_config_flag_parses(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch(
                "sys.argv",
                ["aido", "research", "topic", "--config", "configs/smoke-test/quick.yaml"],
            ):
                main()
            args = mock.call_args[0][0]
            assert args.config == "configs/smoke-test/quick.yaml"

    def test_research_config_flag_default_none(self):
        with patch("aido.cli.cmd_research") as mock:
            with patch("sys.argv", ["aido", "research", "topic"]):
                main()
            args = mock.call_args[0][0]
            assert args.config is None

    def test_review_parses_optional_focus(self):
        with patch("aido.cli.cmd_review") as mock:
            with patch("sys.argv", ["aido", "review", "security focus"]):
                main()
            args = mock.call_args[0][0]
            assert args.query == "security focus"

    def test_review_no_focus(self):
        with patch("aido.cli.cmd_review") as mock:
            with patch("sys.argv", ["aido", "review"]):
                main()
            args = mock.call_args[0][0]
            assert args.query is None

    def test_build_default_target(self):
        with patch("aido.cli.cmd_build") as mock:
            with patch("sys.argv", ["aido", "build"]):
                main()
            args = mock.call_args[0][0]
            assert args.target == "all"

    def test_build_specific_target(self):
        with patch("aido.cli.cmd_build") as mock:
            with patch("sys.argv", ["aido", "build", "--target", "rust"]):
                main()
            args = mock.call_args[0][0]
            assert args.target == "rust"

    def test_tests_default_target(self):
        with patch("aido.cli.cmd_test_suite") as mock:
            with patch("sys.argv", ["aido", "tests"]):
                main()
            args = mock.call_args[0][0]
            assert args.target == "all"

    def test_fix_parses_bug_and_jira(self):
        with patch("aido.cli.cmd_fix") as mock:
            with patch("sys.argv", ["aido", "fix", "button broken", "--jira", "HEG-99"]):
                main()
            args = mock.call_args[0][0]
            assert args.bug == "button broken"
            assert args.jira == "HEG-99"

    def test_implement_parses_spec_and_jira(self):
        with patch("aido.cli.cmd_implement") as mock:
            with patch("sys.argv", ["aido", "implement", "build feature", "--jira", "HEG-42"]):
                main()
            args = mock.call_args[0][0]
            assert args.spec == "build feature"
            assert args.jira == "HEG-42"
            assert not args.no_branch

    def test_implement_no_branch(self):
        with patch("aido.cli.cmd_implement") as mock:
            with patch(
                "sys.argv", ["aido", "implement", "update docs", "--jira", "HEG-42", "--no-branch"]
            ):
                main()
            args = mock.call_args[0][0]
            assert args.no_branch is True

    def test_resume_parses_thread_and_decision(self):
        with patch("aido.cli.cmd_resume") as mock:
            with patch("sys.argv", ["aido", "resume", "abc123", "approve"]):
                main()
            args = mock.call_args[0][0]
            assert args.thread_id == "abc123"
            assert args.decision == "approve"
            assert args.type == "implement"

    def test_resume_fix_type(self):
        with patch("aido.cli.cmd_resume") as mock:
            with patch("sys.argv", ["aido", "resume", "abc123", "approve", "--type", "fix"]):
                main()
            args = mock.call_args[0][0]
            assert args.type == "fix"

    def test_resume_with_replay_flag(self):
        with patch("aido.cli.cmd_resume") as mock:
            with patch(
                "sys.argv", ["aido", "resume", "abc123", "continue", "--replay", "merge_findings"]
            ):
                main()
            args = mock.call_args[0][0]
            assert args.replay == "merge_findings"
            assert args.skip is None

    def test_resume_with_skip_flag(self):
        with patch("aido.cli.cmd_resume") as mock:
            with patch(
                "sys.argv", ["aido", "resume", "abc123", "continue", "--skip", "gemini_researcher"]
            ):
                main()
            args = mock.call_args[0][0]
            assert args.skip == "gemini_researcher"
            assert args.replay is None

    def test_pause_command(self):
        with patch("aido.cli.cmd_pause") as mock:
            with patch("sys.argv", ["aido", "pause", "thread-xyz"]):
                main()
            args = mock.call_args[0][0]
            assert args.thread_id == "thread-xyz"
            assert args.force is False

    def test_pause_force_flag(self):
        with patch("aido.cli.cmd_pause") as mock:
            with patch("sys.argv", ["aido", "pause", "thread-xyz", "--force"]):
                main()
            args = mock.call_args[0][0]
            assert args.force is True

    def test_snapshots_command(self):
        with patch("aido.cli.cmd_snapshots") as mock:
            with patch("sys.argv", ["aido", "snapshots", "thread-xyz"]):
                main()
            args = mock.call_args[0][0]
            assert args.thread_id == "thread-xyz"

    def test_ping_command(self):
        with patch("aido.cli.cmd_test_backends") as mock:
            with patch("sys.argv", ["aido", "ping"]):
                main()
            mock.assert_called_once()


class TestConfigFlag:
    """Test that --config flag properly controls model loading."""

    def test_explicit_config_preserves_yaml_models(self, tmp_path):
        """When --config is provided, YAML model lists must NOT be overwritten by depth presets."""
        import yaml

        # Create a locked config with API-only models
        config = {
            "mode": "dual",
            "claude_researcher": {
                "search_prompt_model": ["sonnet"],
                "initial_queries": 1,
                "search_model": ["api:gemini-3-flash-medium"],
                "search_sources_per_round": 3,
                "max_search_iterations": 1,
                "analysis_model": ["sonnet"],
                "compile_model": ["sonnet"],
            },
            "gemini_researcher": {
                "model": ["api:gemini-3-flash-medium"],
                "internal_search_queries": 1,
                "internal_gap_queries": 0,
                "target_sources": 3,
                "max_external_iterations": 1,
            },
            "synthesis": {"model": ["sonnet"]},
            "prompt_style": {"craft_prompt": "brief"},
            "timeouts": {
                "claude_call_s": 90,
                "gemini_call_s": 90,
                "total_run_s": 1800,
                "gap_analysis_min_remaining_s": 180,
            },
        }
        config_path = tmp_path / "locked.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        from aido.research_config import load_research_config

        # Simulate what cmd_research does with --config
        research_cfg = load_research_config(str(config_path))

        # The key assertion: after loading, models should be exactly what's in YAML
        assert research_cfg.claude_researcher.search_model == ["api:gemini-3-flash-medium"]
        assert research_cfg.gemini_researcher.model == ["api:gemini-3-flash-medium"]
        assert research_cfg.claude_researcher.search_prompt_model == ["sonnet"]

    def test_no_config_flag_uses_graduated_chains(self):
        """Without --config, depth presets should build graduated model chains."""
        from aido.depth import DEPTH_QUICK, build_researcher_chain, build_search_chain

        search_chain = build_search_chain(DEPTH_QUICK)
        researcher_chain = build_researcher_chain(DEPTH_QUICK)

        # Search chain has multiple entries with CLI + API models
        assert len(search_chain) >= 3
        assert any(m.startswith("api:") for m in search_chain)
        assert any(not m.startswith("api:") for m in search_chain)
        # quick depth uses the MCP graph — researcher chain is empty by design
        assert researcher_chain == []


class TestProfileConfigMap:
    """Invariant tests: DEPTH_PROFILE_CONFIG_MAP metered API profile entries must be solo-mode YAML files."""

    def test_every_metered_api_config_exists_and_is_solo(self):
        """Each metered API profile config in DEPTH_PROFILE_CONFIG_MAP must exist and be solo mode."""
        from aido.depth import DEPTH_PROFILE_CONFIG_MAP, MODE_SOLO
        from aido.research_config import load_research_config

        for (depth, profile), cfg_path in DEPTH_PROFILE_CONFIG_MAP.items():
            if profile != METERED_PROFILE:
                continue
            loaded = load_research_config(cfg_path)
            assert loaded.mode == MODE_SOLO, (
                f"{cfg_path} must be solo mode (no Gemini); got mode={loaded.mode!r}"
            )

    def test_personal_cli_configs_are_non_solo(self):
        """personal-cli configs must require Gemini (non-solo)."""
        from aido.depth import DEPTH_PROFILE_CONFIG_MAP, DEPTH_QUICK, MODE_SOLO
        from aido.research_config import load_research_config

        for (depth, profile), cfg_path in DEPTH_PROFILE_CONFIG_MAP.items():
            if profile != "personal-cli" or depth == DEPTH_QUICK:
                continue
            loaded = load_research_config(cfg_path)
            assert loaded.mode != MODE_SOLO, (
                f"{cfg_path} should require Gemini (non-solo); got mode={loaded.mode!r}"
            )


class TestStreamGraphResilience:
    """Tests for _stream_graph handling edge cases."""

    def _run_stream(self, mock_graph, thread_id="test-thread", **kwargs):
        """Helper to run _stream_graph with all required mocks.

        Mocks ``subprocess.Popen`` — ``_stream_graph`` fire-and-forget
        publishes ``aido.run.started``/``aido.run.completed`` to NATS via a
        real ``ai internal publish`` subprocess (cli.py ~508, ~1084). These
        tests exercise pause/timeout/None-update handling, not NATS
        publishing, so they have no business making real subprocess/network
        calls. Unmocked, they were the direct producer of the TASK-0
        orphans: a census found 48 processes stuck in `ai internal publish`
        for 3+ days, all carrying these tests' run_ids (test-pause,
        test-meta, test-none, test-no-timeout). The underlying hang was
        nats-py's own initial-connect retry loop never terminating — fixed
        at its real boundary in ai-cli-utils (NATSClient.connect(),
        TASK-0) and regression-tested there directly against a real,
        unmocked, unreachable NATS server. Mocking Popen here does not mask
        that fix; it stops an unrelated test suite from being a repeat
        trigger for whatever the next NATS-boundary bug turns out to be.
        """
        with (
            patch("aido.cli._init_run_log", return_value="/dev/null"),
            patch("aido.cli._active_log"),
            patch("aido.cli.RunMetadata") as mock_meta_cls,
            patch("aido.cli.clear_pause"),
            patch("aido.cli.is_paused", return_value=False),
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_meta = MagicMock()
            mock_meta.pause_count = 0
            mock_meta.summary.return_value = ""
            mock_meta_cls.load_or_create.return_value = mock_meta
            result = _stream_graph(
                mock_graph,
                {"query": "test"},
                {"configurable": {"thread_id": thread_id}},
                "research",
                **kwargs,
            )
            assert mock_popen.call_count == 2, (
                "expected exactly the aido.run.started + aido.run.completed "
                "fire-and-forget publishes, both mocked"
            )
            for call in mock_popen.call_args_list:
                cmd = call.args[0]
                assert cmd[:3] == ["ai", "internal", "publish"]
            return result

    def test_skips_none_updates_from_nodes(self):
        """Regression: nodes returning None should not crash _stream_graph."""
        mock_graph = MagicMock()
        mock_graph.stream.return_value = [
            {"node_a": {"result": "ok"}},
            {"node_b": None},
            {"node_c": {"output": "done"}},
        ]
        result = self._run_stream(mock_graph, thread_id="test-none")
        assert result.get("result") == "ok"
        assert result.get("output") == "done"

    def test_total_timeout_zero_means_no_limit(self):
        """total_timeout_s=0 should mean no timeout — all nodes run."""
        mock_graph = MagicMock()
        mock_graph.stream.return_value = [
            {"node_a": {"result": "first"}},
            {"node_b": {"result": "second"}},
        ]
        result = self._run_stream(mock_graph, thread_id="test-no-timeout", total_timeout_s=0)
        assert result.get("result") == "second"

    def test_stream_graph_pauses_on_signal(self):
        """When is_paused returns True after a node, graph should stop."""
        import time as _time

        mock_graph = MagicMock()
        mock_graph.stream.return_value = [
            {"node_a": {"result": "first"}},
            {"node_b": {"result": "second"}},
        ]
        # paused_at must return a time AFTER _pause_cleared_at (set to time.time()
        # at _stream_graph start) so the pause is not treated as stale (TASK-0 T-03:
        # was the pause-file mtime, now the aido.run_status.paused_at column).
        future_time = _time.time() + 100
        with (
            patch("aido.cli._init_run_log", return_value="/dev/null"),
            patch("aido.cli._active_log"),
            patch("aido.cli.RunMetadata") as mock_meta_cls,
            patch("aido.cli.clear_pause"),
            patch("aido.cli.is_paused", side_effect=[False, True]),
            patch("aido.run_status_store.paused_at", return_value=future_time),
        ):
            mock_meta = MagicMock()
            mock_meta.pause_count = 0
            mock_meta.summary.return_value = ""
            mock_meta_cls.load_or_create.return_value = mock_meta
            result = _stream_graph(
                mock_graph,
                {"query": "test"},
                {"configurable": {"thread_id": "test-pause"}},
                "research",
            )
        # Both nodes ran but pause was detected after node_b — node_b's updates are included
        assert result.get("result") == "second"
        # end_session called with paused=True
        mock_meta.end_session.assert_called_once()
        call_kwargs = mock_meta.end_session.call_args[1]
        assert call_kwargs.get("paused") is True

    def test_stream_graph_returns_run_meta(self):
        """_stream_graph should return _run_meta in the result."""
        mock_graph = MagicMock()
        mock_graph.stream.return_value = [
            {"node_a": {"result": "ok"}},
        ]
        result = self._run_stream(mock_graph, thread_id="test-meta")
        assert "_run_meta" in result


class TestResolveNodeAlias:
    """Test _resolve_node_alias maps display labels to LangGraph node names."""

    def test_gemini_research_resolves_to_gemini_researcher(self):
        from aido.cli import _resolve_node_alias

        assert _resolve_node_alias("gemini_research") == "gemini_researcher"

    def test_claude_research_resolves_to_claude_researcher(self):
        from aido.cli import _resolve_node_alias

        assert _resolve_node_alias("claude_research") == "claude_researcher"

    def test_synthesis_resolves_to_merge_findings(self):
        from aido.cli import _resolve_node_alias

        assert _resolve_node_alias("synthesis") == "merge_findings"

    def test_actual_node_name_passes_through(self):
        from aido.cli import _resolve_node_alias

        assert _resolve_node_alias("gemini_researcher") == "gemini_researcher"
        assert _resolve_node_alias("claude_researcher") == "claude_researcher"
        assert _resolve_node_alias("commit_report") == "commit_report"

    def test_skip_resolves_alias_before_update_state(self):
        """_resume_skip should resolve 'gemini_research' to 'gemini_researcher'."""
        from aido.cli import _resume_skip

        mock_graph = MagicMock()
        config = {"configurable": {"thread_id": "test-alias"}}

        with (
            patch("aido.cli._checkpoint_recovery_point", return_value=None),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.cli._print_resume_result"),
        ):
            _resume_skip(mock_graph, config, "research", "test-alias", "gemini_research")

            # Should call update_state with the resolved name, not the alias
            mock_graph.update_state.assert_called_once_with(
                config, values={}, as_node="gemini_researcher"
            )


class TestCheckpointNativeResume:
    """CLI recovery paths prefer durable checkpoint history over state files."""

    @staticmethod
    def _point():
        from aido.checkpoint_recovery import RecoveryPoint

        return RecoveryPoint(
            node_name="claude_researcher",
            checkpoint_id="checkpoint-1234567890",
            state={"claude_findings": "durable result"},
            config={"configurable": {"thread_id": "native", "checkpoint_id": "child"}},
            parent_config={"configurable": {"thread_id": "native", "checkpoint_id": "parent"}},
        )

    def test_replay_streams_from_durable_parent(self):
        from aido.cli import _resume_replay

        graph = MagicMock()
        config = {"configurable": {"thread_id": "native"}}
        with (
            patch("aido.cli._checkpoint_recovery_point", return_value=self._point()),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={"merged_report": "done"}) as stream,
            patch("aido.cli._print_resume_result"),
        ):
            _resume_replay(graph, config, "research", "native", "claude_researcher")

        stream.assert_called_once_with(graph, None, self._point().parent_config, "research")

    def test_skip_recreates_durable_node_output(self):
        from aido.cli import _resume_skip

        graph = MagicMock()
        config = {"configurable": {"thread_id": "native"}}
        point = self._point()
        with (
            patch("aido.cli._checkpoint_recovery_point", return_value=point),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.cli._print_resume_result"),
        ):
            _resume_skip(graph, config, "research", "native", "claude_researcher")

        graph.update_state.assert_called_once_with(
            point.parent_config, values=point.state, as_node="claude_researcher"
        )

    def test_restore_branches_from_durable_parent(self):
        from aido.cli import _resume_restore

        graph = MagicMock()
        config = {"configurable": {"thread_id": "native"}}
        point = self._point()
        with (
            patch("aido.cli._checkpoint_recovery_point", return_value=point),
        ):
            _resume_restore(graph, config, "research", "native", "claude_researcher")

        graph.update_state.assert_called_once_with(
            point.parent_config, values=point.state, as_node="claude_researcher"
        )

    def test_snapshots_lists_node_io_and_checkpoint_recovery_points(self, tmp_path, capsys):
        from argparse import Namespace

        from aido.cli import cmd_snapshots

        point = self._point()
        node_io_dir = tmp_path / "node-io"
        node_io_dir.mkdir()
        (node_io_dir / "000_claude_researcher.json").write_text(
            '{"model": "test", "prompt_chars": 10, "response_chars": 20}'
        )
        with (
            patch("aido.graphs_research.build_research_graph", return_value=MagicMock()),
            patch("aido.cli._checkpoint_recovery_listing", return_value=[point]),
            patch("aido.cli.get_node_io_dir", return_value=str(node_io_dir)),
            patch("aido.cli.RunMetadata.load_or_create") as run_meta,
        ):
            run_meta.return_value.sessions = []
            run_meta.return_value.pause_count = 0
            cmd_snapshots(Namespace(thread_id="native", type="research"))

        logged = capsys.readouterr().out
        assert "Node I/O snapshots (1)" in logged
        assert "000_claude_researcher.json  [test] 10→20 chars" in logged
        assert "Checkpoint recovery points (1)" in logged
        assert point.checkpoint_id in logged
        assert point.node_name in logged

    def test_replay_without_durable_checkpoint_does_not_stream(self, capsys):
        from aido.cli import _resume_replay

        graph = MagicMock()
        config = {"configurable": {"thread_id": "no-checkpoint"}}
        with (
            patch("aido.cli._checkpoint_recovery_point", return_value=None),
            patch("aido.cli._stream_graph") as stream,
        ):
            _resume_replay(graph, config, "research", "no-checkpoint", "claude_researcher")

        stream.assert_not_called()
        assert "No durable checkpoint" in capsys.readouterr().out


class TestResumeAutoCommit:
    """Test auto-commit recovery when resume finds an uncommitted report."""

    def _make_args(self, thread_id="test-auto", decision="continue"):
        args = argparse.Namespace()
        args.thread_id = thread_id
        args.decision = decision
        args.type = "research"
        args.replay = None
        args.skip = None
        args.restore = None
        return args

    def test_auto_commit_when_graph_terminal_with_uncommitted_report(self, tmp_path):
        """When graph returns nothing but checkpoint has report_content, auto-commit."""
        from aido.cli import cmd_resume

        report_path = str(tmp_path / "report.md")  # Does not exist yet

        mock_graph = MagicMock()
        # get_state returns checkpoint with report but no file on disk
        mock_state = MagicMock()
        mock_state.values = {
            "report_content": "# Research Report\nLots of content...",
            "report_path": report_path,
            "merged_report": "# Research Report\nLots of content...",
            "research_prompt": "test query",
            "research_config": {},
        }
        mock_graph.get_state.return_value = mock_state

        with (
            patch("aido.graphs_research.build_research_graph", return_value=mock_graph),
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.cli_backends.log_event") as mock_log,
            patch("aido.nodes.commit_report_node") as mock_commit,
            patch("shutil.which", return_value="/usr/bin/claude"),
        ):
            cmd_resume(self._make_args())

            # Auto-commit should have been triggered
            mock_commit.assert_called_once_with(mock_state.values)
            # Should log the auto-commit
            mock_log.assert_any_call(
                "[auto-commit] Report exists in state but was never committed — committing now"
            )

    def test_no_auto_commit_when_graph_returns_result(self, tmp_path):
        """When graph returns synthesis normally, no auto-commit."""
        from aido.cli import cmd_resume

        mock_graph = MagicMock()

        with (
            patch("aido.graphs_research.build_research_graph", return_value=mock_graph),
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={"merged_report": "report content"}),
            patch("aido.nodes.commit_report_node") as mock_commit,
            patch("shutil.which", return_value="/usr/bin/claude"),
        ):
            cmd_resume(self._make_args())

            # get_state should NOT be called — graph returned output
            mock_graph.get_state.assert_not_called()
            mock_commit.assert_not_called()

    def test_no_auto_commit_when_report_already_on_disk(self, tmp_path):
        """When report file already exists on disk, skip auto-commit (already committed)."""
        from aido.cli import cmd_resume

        report_path = str(tmp_path / "report.md")
        with open(report_path, "w") as f:
            f.write("# Already committed report")

        mock_graph = MagicMock()
        mock_state = MagicMock()
        mock_state.values = {
            "report_content": "# Research Report",
            "report_path": report_path,
            "merged_report": "# Research Report",
            "research_prompt": "test",
            "research_config": {},
        }
        mock_graph.get_state.return_value = mock_state

        with (
            patch("aido.graphs_research.build_research_graph", return_value=mock_graph),
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.nodes.commit_report_node") as mock_commit,
            patch("shutil.which", return_value="/usr/bin/claude"),
        ):
            cmd_resume(self._make_args())

            # Should NOT auto-commit — file exists
            mock_commit.assert_not_called()

    def test_no_auto_commit_when_no_report_content_in_state(self, tmp_path):
        """When checkpoint has no report_content, skip auto-commit."""
        from aido.cli import cmd_resume

        mock_graph = MagicMock()
        mock_state = MagicMock()
        mock_state.values = {
            "research_prompt": "test",
            "claude_findings": "some findings",
        }
        mock_graph.get_state.return_value = mock_state

        with (
            patch("aido.graphs_research.build_research_graph", return_value=mock_graph),
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.nodes.commit_report_node") as mock_commit,
            patch("shutil.which", return_value="/usr/bin/claude"),
        ):
            cmd_resume(self._make_args())

            mock_commit.assert_not_called()

    def test_no_auto_commit_for_non_research_graph(self, tmp_path):
        """Auto-commit only applies to research graphs, not review/implement."""
        from aido.cli import cmd_resume

        mock_graph = MagicMock()

        args = self._make_args()
        args.type = "review"

        with (
            patch("aido.graphs.build_review_graph", return_value=mock_graph),
            patch("aido.cli._load_api_key_from_keychain"),
            patch("aido.cli.clear_pause"),
            patch("aido.cli._stream_graph", return_value={}),
            patch("aido.nodes.commit_report_node") as mock_commit,
            patch("shutil.which", return_value="/usr/bin/claude"),
        ):
            cmd_resume(args)

            mock_graph.get_state.assert_not_called()
            mock_commit.assert_not_called()


class TestCheckDepsAndAutoUpdate:
    """Tests for _check_deps_and_auto_update — hash-based dep staleness check."""

    @pytest.fixture(autouse=True)
    def _exercise_real_dep_check(self, monkeypatch):
        # The suite-wide conftest guard sets AIDO_NO_DEP_CHECK=1 (TASK-0 T-a) so
        # no test shells out to reinstall. These tests exercise the real hash/
        # reinstall logic, so opt back out of the guard for this class.
        monkeypatch.delenv("AIDO_NO_DEP_CHECK", raising=False)

    def test_happy_path_when_hashes_match_then_no_reinstall(self, tmp_path, monkeypatch):
        import hashlib

        # Create a pyproject.toml with known deps
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\ndependencies = ["click>=8.0", "requests"]\n')

        # Pre-compute the expected hash
        deps = sorted(["click>=8.0", "requests"])
        expected_hash = hashlib.sha256("\n".join(deps).encode()).hexdigest()[:16]

        # Write matching hash — use AIDO_HOME so _aido_data_dir() finds it
        aido_dir = tmp_path / ".aido"
        aido_dir.mkdir()
        (aido_dir / "deps_hash").write_text(expected_hash)
        monkeypatch.setenv("AIDO_HOME", str(aido_dir))

        with (
            patch("aido.cli._get_aido_repo", return_value=str(tmp_path)),
            patch("subprocess.run") as mock_run,
        ):
            _check_deps_and_auto_update()
            # pip install should NOT have been called
            mock_run.assert_not_called()

    def test_deps_changed_when_hash_mismatch_then_triggers_pip_install(self, tmp_path, monkeypatch):
        pyproject = tmp_path / "pyproject.toml"
        pyproject.write_text('[project]\ndependencies = ["click>=8.0", "requests"]\n')

        # Write a stale hash — use AIDO_HOME so _aido_data_dir() finds it
        aido_dir = tmp_path / ".aido"
        aido_dir.mkdir()
        (aido_dir / "deps_hash").write_text("old_stale_hash")
        monkeypatch.setenv("AIDO_HOME", str(aido_dir))

        mock_result = MagicMock()
        mock_result.returncode = 0

        with (
            patch("aido.cli._get_aido_repo", return_value=str(tmp_path)),
            patch("subprocess.run", return_value=mock_result) as mock_run,
        ):
            _check_deps_and_auto_update()
            # pip install should have been called
            mock_run.assert_called_once()
            cmd = mock_run.call_args[0][0]
            assert "pip" in cmd
            assert "install" in cmd

    def test_env_var_when_aido_no_dep_check_set_then_skips(self, tmp_path):
        with patch.dict(os.environ, {"AIDO_NO_DEP_CHECK": "1"}):
            with patch("aido.cli._get_aido_repo") as mock_repo:
                _check_deps_and_auto_update()
                # Should return immediately, never touch the repo
                mock_repo.assert_not_called()

    def test_missing_pyproject_when_file_absent_then_silent_failure(self, tmp_path):
        with (
            patch("aido.cli._get_aido_repo", return_value=str(tmp_path)),
            patch("subprocess.run") as mock_run,
        ):
            # No pyproject.toml exists in tmp_path — should not crash
            _check_deps_and_auto_update()
            mock_run.assert_not_called()


class TestConftestDepCheckGuard:
    """TASK-0 T-a: the conftest sets AIDO_NO_DEP_CHECK=1 suite-wide so no test
    shells out to `uv pip install -e` (~0.7s each) on a main() call — a latency
    AND correctness (shared-.venv mutation) leak caused by the per-test AIDO_HOME
    redirect starving the dep-hash cache."""

    def test_conftest_sets_no_dep_check_env(self):
        # Active in a normal test (this class does NOT opt out of the guard).
        assert os.environ.get("AIDO_NO_DEP_CHECK") == "1"

    def test_main_does_not_reinstall_under_test_env(self):
        # With the guard active, _check_deps_and_auto_update must return before
        # touching the repo or shelling out — no reinstall side effect.
        with (
            patch("aido.cli._get_aido_repo") as mock_repo,
            patch("subprocess.run") as mock_run,
        ):
            _check_deps_and_auto_update()
            mock_repo.assert_not_called()
            mock_run.assert_not_called()


class TestSpendGemini:
    def _args(self, year_month=None):
        import argparse

        ns = argparse.Namespace()
        ns.year_month = year_month
        return ns

    def test_returns_usage_summary(self, capsys):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "year_month": "2026-04",
            "total_calls": 10,
            "successful_calls": 9,
            "dr_calls": 2,
            "total_input_tokens": 50000,
            "total_output_tokens": 12000,
            "by_tier": {"oauth_cli": 7, "paid_api": 3},
            "by_model": {"gemini-3.1-pro": 5, "gemini-3-flash": 5},
        }
        mock_resp.raise_for_status = MagicMock()

        with (
            patch.dict(
                os.environ,
                {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "key"},
            ),
            patch("httpx.get", return_value=mock_resp) as mock_get,
        ):
            cmd_spend_gemini(self._args())

        mock_get.assert_called_once()
        captured = capsys.readouterr()
        assert "9/10 successful" in captured.out
        assert "2 deep-research" in captured.out
        assert "50,000 in" in captured.out

    def test_missing_env_vars_logs_error(self, capsys):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("AIDO_PLATFORM_API_URL", None)
            os.environ.pop("AIDO_PLATFORM_API_KEY", None)
            cmd_spend_gemini(self._args())
        captured = capsys.readouterr()
        assert "AIDO_PLATFORM_API_URL" in captured.out

    def test_http_error_logs_and_does_not_raise(self, capsys):
        with (
            patch.dict(
                os.environ,
                {"AIDO_PLATFORM_API_URL": "http://hw", "AIDO_PLATFORM_API_KEY": "key"},
            ),
            patch("httpx.get", side_effect=Exception("connection refused")),
        ):
            cmd_spend_gemini(self._args())
        captured = capsys.readouterr()
        assert "connection refused" in captured.out


class TestCmdSpendDispatch:
    """cmd_spend routes 'gemini' positional to cmd_spend_gemini."""

    def _args(self, amount=None):
        import argparse

        ns = argparse.Namespace()
        ns.amount = amount
        ns.note = None
        ns.year_month = None
        return ns

    def test_gemini_positional_dispatches_to_cmd_spend_gemini(self, capsys):
        with patch("aido.cli.cmd_spend_gemini") as mock_gemini:
            cmd_spend(self._args(amount="gemini"))
        mock_gemini.assert_called_once()

    def test_numeric_amount_records_spend(self):
        # A numeric amount records a spend report via the spend_store (TASK-0 T-03:
        # aido_obs.spend_reports, not a JSONL file).
        with patch("aido.spend_store.record_spend") as mock_record:
            cmd_spend(self._args(amount="12.50"))
        mock_record.assert_called_once()
        assert mock_record.call_args.kwargs["amount_usd"] == 12.5

    def test_invalid_amount_logs_error_and_returns(self, capsys):
        cmd_spend(self._args(amount="notanumber"))
        captured = capsys.readouterr()
        assert "Invalid amount" in captured.out


class TestExtractStubPrompt:
    """Tests for _extract_stub_prompt — auto-registration from stub docs."""

    _STUB_DOC = """\
---
title: "Test Research"
status: stub
---

# Test Research

## Appendix: Research Prompt

**Registry ID:** TBD

**Full prompt:**

```
You are a test researcher. Answer the question.
```
"""

    def test_extracts_prompt_from_valid_stub(self, tmp_path):
        doc = tmp_path / "stub.md"
        doc.write_text(self._STUB_DOC)
        result = _extract_stub_prompt(str(doc))
        assert result == "You are a test researcher. Answer the question."

    def test_returns_none_for_non_stub_doc(self, tmp_path):
        doc = tmp_path / "active.md"
        doc.write_text(self._STUB_DOC.replace("status: stub", "status: complete"))
        assert _extract_stub_prompt(str(doc)) is None

    def test_returns_none_for_missing_file(self, tmp_path):
        assert _extract_stub_prompt(str(tmp_path / "nonexistent.md")) is None

    def test_returns_none_when_no_appendix_section(self, tmp_path):
        doc = tmp_path / "stub.md"
        doc.write_text("---\nstatus: stub\n---\n\n# No appendix here\n")
        assert _extract_stub_prompt(str(doc)) is None


class TestSpawnResearchDetached:
    """Tests for _spawn_research_detached — auto-detach background process spawning."""

    def _call(self, tmp_path, monkeypatch, report=None, prompt="", argv=None):
        """Helper: call _spawn_research_detached with mocked subprocess and Path.home."""
        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/aido")
        monkeypatch.setattr("sys.argv", argv or ["aido", "research"])
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        mock_proc = MagicMock()
        mock_proc.pid = 1234
        args = argparse.Namespace(report=report, prompt=prompt)
        with patch("subprocess.Popen", return_value=mock_proc) as mock_popen:
            _spawn_research_detached(args)
        return mock_popen, mock_proc

    def test_uses_report_stem_as_log_slug(self, tmp_path, monkeypatch):
        mock_popen, _ = self._call(
            tmp_path,
            monkeypatch,
            report="my-topic.md",
            argv=["aido", "research", "--report", "my-topic.md"],
        )
        logfile = mock_popen.call_args[1]["stdout"].name
        assert "my-topic" in logfile

    def test_uses_prompt_words_as_slug_when_no_report(self, tmp_path, monkeypatch):
        mock_popen, _ = self._call(
            tmp_path,
            monkeypatch,
            prompt="linear vs sqlite task system",
            argv=["aido", "research", "linear vs sqlite task system"],
        )
        logfile = mock_popen.call_args[1]["stdout"].name
        assert "linear" in logfile

    def test_appends_detached_flag_and_preserves_argv(self, tmp_path, monkeypatch):
        mock_popen, _ = self._call(
            tmp_path,
            monkeypatch,
            report="foo.md",
            argv=["aido", "research", "--report", "foo.md", "-d", "thorough"],
        )
        cmd = mock_popen.call_args[0][0]
        assert cmd[-1] == "--detached"
        assert "--report" in cmd
        assert "foo.md" in cmd
        assert "-d" in cmd
        assert "thorough" in cmd

    def test_prints_pid_and_logfile(self, tmp_path, monkeypatch, capsys):
        mock_popen, mock_proc = self._call(
            tmp_path,
            monkeypatch,
            report="bar.md",
            argv=["aido", "research", "--report", "bar.md"],
        )
        mock_proc.pid = 5555
        # Re-run to capture stdout with the specific PID
        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/aido")
        monkeypatch.setattr("sys.argv", ["aido", "research", "--report", "bar.md"])
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        proc2 = MagicMock()
        proc2.pid = 5555
        args = argparse.Namespace(report="bar.md", prompt="")
        with patch("subprocess.Popen", return_value=proc2):
            _spawn_research_detached(args)
        out = capsys.readouterr().out
        assert "PID: 5555" in out
        assert "bar" in out


class TestRegisterStubIfNeeded:
    """Tests for _register_stub_if_needed — stub DB registration and file injection."""

    _STUB_CONTENT = (
        "---\ntitle: Test Research\nstatus: stub\nsource: claude-sonnet-4-6\n---\n\n"
        "## Appendix: Research Prompt\n\n"
        "**Registry ID:** TBD (register via `aido draft research` before firing)\n\n"
        "**Full prompt:**\n\n```\nResearch the topic thoroughly.\n```\n"
    )

    def _make_stub(self, tmp_path, content=None):
        p = tmp_path / "stub.md"
        p.write_text(content or self._STUB_CONTENT)
        return p

    def _mock_registration(self, monkeypatch, rid="R-99"):
        monkeypatch.setattr(
            "aido.cli._get_next_registry_id"
            if hasattr(
                __import__("aido.cli", fromlist=["_get_next_registry_id"]), "_get_next_registry_id"
            )
            else "aido.graphs_prompt_draft._get_next_registry_id",
            lambda _: rid,
            raising=False,
        )

    def _call(self, tmp_path, monkeypatch, content=None, rid="R-99"):
        stub = self._make_stub(tmp_path, content)
        monkeypatch.setattr("aido.graphs_prompt_draft._get_next_registry_id", lambda _: rid)
        monkeypatch.setattr("aido.graphs_prompt_draft._create_draft_row", lambda *a, **kw: True)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=str(tmp_path), stderr="")
            result = _register_stub_if_needed(str(stub), "fixture-owner")
        return result, stub

    def test_injects_registry_id_into_frontmatter(self, tmp_path, monkeypatch):
        rid, stub = self._call(tmp_path, monkeypatch, rid="R-99")
        assert rid == "R-99"
        content = stub.read_text()
        assert "registry_id: R-99" in content

    def test_updates_appendix_registry_id_line(self, tmp_path, monkeypatch):
        rid, stub = self._call(tmp_path, monkeypatch, rid="R-99")
        content = stub.read_text()
        assert "**Registry ID:** R-99" in content
        assert "TBD" not in content

    def test_idempotent_returns_existing_id(self, tmp_path, monkeypatch):
        existing = (
            "---\ntitle: Test\nstatus: stub\nsource: claude\nregistry_id: R-42\n---\n\nContent.\n"
        )
        monkeypatch.setattr("aido.graphs_prompt_draft._get_next_registry_id", lambda _: "R-99")
        stub = self._make_stub(tmp_path, existing)
        result = _register_stub_if_needed(str(stub), "fixture-owner")
        assert result == "R-42"
        assert "R-99" not in stub.read_text()

    def test_skips_non_stub_files(self, tmp_path, monkeypatch):
        content = "---\ntitle: Done\nstatus: complete\nsource: opus\n---\n\nFindings here.\n"
        stub = self._make_stub(tmp_path, content)
        monkeypatch.setattr("aido.graphs_prompt_draft._get_next_registry_id", lambda _: "R-99")
        result = _register_stub_if_needed(str(stub), "fixture-owner")
        assert result == ""
        assert "registry_id" not in stub.read_text()

    def test_returns_empty_for_missing_file(self, tmp_path):
        result = _register_stub_if_needed(str(tmp_path / "nonexistent.md"), "fixture-owner")
        assert result == ""

    def test_pre_allocated_rid_passed_to_detached_child(self, tmp_path, monkeypatch):
        """_spawn_research_detached passes --registry-id when pre_allocated_rid is set."""
        monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/aido")
        monkeypatch.setattr("sys.argv", ["aido", "research", "--report", "stub.md"])
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        mock_proc = MagicMock()
        mock_proc.pid = 9999
        args = argparse.Namespace(report="stub.md", prompt="")
        with patch("subprocess.Popen", return_value=mock_proc) as mock_popen:
            _spawn_research_detached(args, pre_allocated_rid="R-77")
        cmd = mock_popen.call_args[0][0]
        assert "--registry-id" in cmd
        assert "R-77" in cmd
