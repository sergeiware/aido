"""Tests for TASK-0: SQLite-backed usage database for research runs."""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from aido.provider_config import AZURE_OPENAI_ROUTE, METERED_API_ROUTE
from aido.tracking.usage_db import (
    DisabledUsageBackend,
    LocalSQLiteBackend,
    PlatformRestBackend,
    UsageBackend,
    build_run_record,
    compute_cost,
    make_usage_backend,
    record_research_run,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SAMPLE_TOKEN_LOG = [
    {
        "node": "claude_research/plan",
        "model": "claude-sonnet-4-6",
        "input_tokens": 1000,
        "output_tokens": 500,
    },
    {
        "node": "claude_research/compile",
        "model": "claude-opus-4-7",
        "input_tokens": 2000,
        "output_tokens": 1000,
        "cache_read_input_tokens": 300,
        "cache_creation_input_tokens": 100,
    },
]


def _make_record(**overrides) -> dict:
    defaults = {
        "run_id": "test-run-001",
        "prompt": "test prompt",
        "depth": "standard",
        "backend": "api",
        "jira_key": "TASK-0",
        "report_path": "/tmp/report.md",
        "started_at": 1000.0,
        "completed_at": 2000.0,
        "token_log": list(_SAMPLE_TOKEN_LOG),
    }
    defaults.update(overrides)
    return build_run_record(**defaults)


# ---------------------------------------------------------------------------
# TestComputeCost
# ---------------------------------------------------------------------------


class TestComputeCost:
    def test_given_opus_when_computed_then_correct_cost(self):
        cost = compute_cost("claude-opus-4-7", 1_000_000, 1_000_000)
        assert cost == pytest.approx(15.00 + 75.00)

    def test_given_sonnet_when_computed_then_correct_cost(self):
        cost = compute_cost("claude-sonnet-4-6", 1_000_000, 1_000_000)
        assert cost == pytest.approx(3.00 + 15.00)

    def test_given_haiku_when_computed_then_correct_cost(self):
        cost = compute_cost("claude-haiku-4-5-20251001", 1_000_000, 1_000_000)
        assert cost == pytest.approx(0.80 + 4.00)

    def test_given_unknown_model_when_computed_then_zero(self):
        cost = compute_cost("gpt-4o-unknown", 1_000_000, 1_000_000)
        assert cost == 0.0

    def test_given_cache_tokens_when_computed_then_included(self):
        cost = compute_cost(
            "claude-opus-4-7",
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=1_000_000,
            cache_creation_tokens=1_000_000,
        )
        assert cost == pytest.approx(1.50 + 18.75)

    def test_given_small_tokens_when_computed_then_fractional_cost(self):
        cost = compute_cost("claude-sonnet-4-6", 100, 50)
        expected = (100 * 3.00 + 50 * 15.00) / 1_000_000
        assert cost == pytest.approx(expected)


# ---------------------------------------------------------------------------
# TestBuildRunRecord
# ---------------------------------------------------------------------------


class TestBuildRunRecord:
    def test_given_token_log_when_built_then_totals_aggregated(self):
        record = _make_record()
        assert record["total_input_tokens"] == 3000
        assert record["total_output_tokens"] == 1500
        assert record["run_id"] == "test-run-001"
        assert record["prompt"] == "test prompt"
        assert len(record["token_events"]) == 2

    def test_given_cache_read_input_tokens_key_when_built_then_handled(self):
        record = _make_record()
        # Second entry uses cache_read_input_tokens (old convention)
        assert record["cache_read_tokens"] == 300
        assert record["cache_creation_tokens"] == 100

    def test_given_new_cache_key_names_when_built_then_preferred(self):
        log = [
            {
                "node": "test",
                "model": "claude-sonnet-4-6",
                "input_tokens": 100,
                "output_tokens": 50,
                "cache_read_tokens": 200,
                "cache_read_input_tokens": 999,  # should be ignored
                "cache_creation_tokens": 80,
                "cache_creation_input_tokens": 888,  # should be ignored
            }
        ]
        record = _make_record(token_log=log)
        assert record["cache_read_tokens"] == 200
        assert record["cache_creation_tokens"] == 80

    def test_given_empty_token_log_when_built_then_zeros(self):
        record = _make_record(token_log=[])
        assert record["total_input_tokens"] == 0
        assert record["total_output_tokens"] == 0
        assert record["cache_read_tokens"] == 0
        assert record["cache_creation_tokens"] == 0
        assert record["cost_usd"] == 0.0
        assert record["token_events"] == []

    def test_given_known_model_when_built_then_cost_nonzero(self):
        record = _make_record()
        assert record["cost_usd"] > 0.0
        # Cost should equal sum of per-event costs
        event_cost_sum = sum(ev["cost_usd"] for ev in record["token_events"])
        assert record["cost_usd"] == pytest.approx(event_cost_sum)


# ---------------------------------------------------------------------------
# TestLocalSQLiteBackend
# ---------------------------------------------------------------------------


class TestLocalSQLiteBackend:
    def test_given_record_when_written_then_readable(self, tmp_path):
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=db_path)
        assert backend.name == "local"

        record = _make_record()
        backend.record_run(record)

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", ("test-run-001",)).fetchone()
        assert run is not None
        assert run["prompt"] == "test prompt"
        assert run["total_input_tokens"] == 3000
        assert run["jira_key"] == "TASK-0"

        events = conn.execute(
            "SELECT * FROM token_events WHERE run_id = ?", ("test-run-001",)
        ).fetchall()
        assert len(events) == 2
        conn.close()

    @pytest.mark.parametrize(
        ("stored_label", "expected_label"),
        [
            ("\x62ms-api", METERED_API_ROUTE),
            ("azure-\x62ms", AZURE_OPENAI_ROUTE),
            ("foundry", "foundry"),
        ],
        ids=["legacy-metered", "legacy-azure", "current"],
    )
    def test_reads_historical_backend_without_rewriting_it(
        self, tmp_path, stored_label, expected_label
    ):
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=db_path)
        record = _make_record(backend=stored_label)
        backend.record_run(record)

        run = backend.get_run(record["run_id"])
        assert run["backend"] == expected_label
        assert backend.get_run("missing") is None

        conn = sqlite3.connect(str(db_path))
        stored = conn.execute("SELECT backend FROM runs WHERE run_id = ?", (record["run_id"],))
        assert stored.fetchone()[0] == stored_label
        conn.close()

    def test_given_duplicate_run_id_when_reinserted_then_idempotent(self, tmp_path):
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=db_path)

        record = _make_record()
        backend.record_run(record)
        backend.record_run(record)

        conn = sqlite3.connect(str(db_path))
        runs = conn.execute(
            "SELECT COUNT(*) FROM runs WHERE run_id = ?", ("test-run-001",)
        ).fetchone()
        assert runs[0] == 1

        events = conn.execute(
            "SELECT COUNT(*) FROM token_events WHERE run_id = ?", ("test-run-001",)
        ).fetchone()
        assert events[0] == 2  # not doubled
        conn.close()

    def test_given_bad_path_when_written_then_exception_swallowed(self):
        backend = LocalSQLiteBackend(db_path="/nonexistent/deeply/nested/dir/usage.db")
        # Should not raise
        backend.record_run(_make_record())


# ---------------------------------------------------------------------------
# TestPlatformRestBackend
# ---------------------------------------------------------------------------


class TestPlatformRestBackend:
    def test_given_no_env_vars_when_record_run_then_noop(self):
        backend = PlatformRestBackend(base_url="", api_key="")
        assert backend.name == "platform"
        # Should not raise
        backend.record_run(_make_record())

    @patch("httpx.post")
    def test_given_valid_config_when_posted_then_correct_endpoint(self, mock_post):
        mock_post.return_value = MagicMock(status_code=200)

        backend = PlatformRestBackend(
            base_url="https://api.example.com",
            api_key="test-key",
        )
        record = _make_record()
        backend.record_run(record)

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[0][0] == "https://api.example.com/api/v1/usage/research/runs/ingest"

        payload = call_args[1]["json"]
        assert "run" in payload
        assert "events" in payload
        assert "ingested_at" in payload
        assert payload["run"]["run_id"] == "test-run-001"
        assert len(payload["events"]) == 2
        assert "token_events" not in payload["run"]

    @patch("httpx.post")
    def test_given_non_200_response_when_posted_then_swallowed(self, mock_post):
        mock_post.return_value = MagicMock(status_code=500, text="Internal Server Error")

        backend = PlatformRestBackend(
            base_url="https://api.example.com",
            api_key="test-key",
        )
        # Should not raise
        backend.record_run(_make_record())


# ---------------------------------------------------------------------------
# TestDisabledUsageBackend
# ---------------------------------------------------------------------------


class TestDisabledUsageBackend:
    def test_given_disabled_when_record_run_then_noop(self):
        backend = DisabledUsageBackend()
        assert backend.name == "disabled"
        backend.record_run(_make_record())


# ---------------------------------------------------------------------------
# TestMakeUsageBackend
# ---------------------------------------------------------------------------


class TestMakeUsageBackend:
    @patch.dict("os.environ", {"AIDO_USAGE_BACKEND": "local"}, clear=False)
    def test_given_env_local_when_made_then_local_backend(self):
        backend = make_usage_backend()
        assert isinstance(backend, LocalSQLiteBackend)

    @patch.dict("os.environ", {"AIDO_USAGE_BACKEND": "platform"}, clear=False)
    def test_given_env_platform_when_made_then_platform_backend(self):
        backend = make_usage_backend()
        assert isinstance(backend, PlatformRestBackend)

    @patch.dict("os.environ", {"AIDO_USAGE_BACKEND": "disabled"}, clear=False)
    def test_given_env_disabled_when_made_then_disabled_backend(self):
        backend = make_usage_backend()
        assert isinstance(backend, DisabledUsageBackend)

    @patch.dict("os.environ", {"AIDO_USAGE_BACKEND": "bogus_name"}, clear=False)
    def test_given_unknown_name_when_made_then_disabled_backend(self):
        backend = make_usage_backend()
        assert isinstance(backend, DisabledUsageBackend)

    @patch.dict(
        "os.environ",
        {"AIDO_USAGE_BACKEND": "", "AIDO_MACHINE_ID": "metered-1.example.test"},
        clear=False,
    )
    def test_given_auto_metered_1_when_made_then_local(self):
        backend = make_usage_backend()
        assert isinstance(backend, LocalSQLiteBackend)

    @patch.dict(
        "os.environ",
        {"AIDO_USAGE_BACKEND": "", "AIDO_MACHINE_ID": "metered-2.example.test"},
        clear=False,
    )
    def test_given_auto_metered_2_when_made_then_local(self):
        backend = make_usage_backend()
        assert isinstance(backend, LocalSQLiteBackend)

    @patch.dict(
        "os.environ",
        {
            "AIDO_USAGE_BACKEND": "",
            "AIDO_MACHINE_ID": "other-host",
            "AIDO_PLATFORM_API_URL": "https://api.example.com",
            "AIDO_PLATFORM_API_KEY": "key123",
        },
        clear=False,
    )
    def test_given_auto_with_api_vars_when_made_then_platform(self):
        backend = make_usage_backend()
        assert isinstance(backend, PlatformRestBackend)

    @patch.dict(
        "os.environ",
        {
            "AIDO_USAGE_BACKEND": "",
            "AIDO_MACHINE_ID": "",
            "AIDO_PLATFORM_API_URL": "",
            "AIDO_PLATFORM_API_KEY": "",
        },
        clear=False,
    )
    def test_given_auto_with_nothing_when_made_then_disabled(self):
        backend = make_usage_backend()
        assert isinstance(backend, DisabledUsageBackend)

    def test_given_name_arg_when_made_then_overrides_env(self):
        with patch.dict("os.environ", {"AIDO_USAGE_BACKEND": "platform"}, clear=False):
            backend = make_usage_backend(name="disabled")
        assert isinstance(backend, DisabledUsageBackend)


# ---------------------------------------------------------------------------
# TestRecordResearchRun
# ---------------------------------------------------------------------------


class TestRecordResearchRun:
    @patch.dict(
        "os.environ",
        {"AIDO_USAGE_BACKEND": "disabled"},
        clear=False,
    )
    def test_given_disabled_backend_when_called_then_no_db_write(self, tmp_path):
        db_path = tmp_path / "should_not_exist.db"
        with patch.dict("os.environ", {"AIDO_USAGE_DB_PATH": str(db_path)}, clear=False):
            record_research_run(
                state={"research_prompt": "test", "depth": "quick"},
                token_log=[],
            )
        assert not db_path.exists()

    @patch.dict(
        "os.environ",
        {
            "AIDO_USAGE_BACKEND": "local",
            "AIDO_RUN_ID": "run-abc-123",
            "AIDO_CLAUDE_BACKEND": "api",
        },
        clear=False,
    )
    def test_given_local_backend_when_called_then_record_written(self, tmp_path):
        db_path = tmp_path / "usage.db"
        with patch.dict("os.environ", {"AIDO_USAGE_DB_PATH": str(db_path)}, clear=False):
            record_research_run(
                state={
                    "research_prompt": "test query",
                    "depth": "standard",
                    "jira_key": "TASK-0",
                    "report_path": "/tmp/report.md",
                    "run_start_time": 1000.0,
                },
                token_log=list(_SAMPLE_TOKEN_LOG),
            )

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        run = conn.execute("SELECT * FROM runs WHERE run_id = ?", ("run-abc-123",)).fetchone()
        assert run is not None
        assert run["prompt"] == "test query"
        assert run["backend"] == "api"
        conn.close()

    @patch("aido.tracking.usage_db.make_usage_backend")
    def test_given_backend_exception_when_called_then_swallowed(self, mock_make):
        mock_backend = MagicMock(spec=UsageBackend)
        mock_backend.name = "local"
        mock_backend.record_run.side_effect = RuntimeError("boom")
        mock_make.return_value = mock_backend

        # Should not raise
        record_research_run(
            state={"research_prompt": "test"},
            token_log=[],
        )

    @patch.dict(
        "os.environ",
        {"AIDO_USAGE_BACKEND": "local", "AIDO_RUN_ID": ""},
        clear=False,
    )
    def test_given_no_run_id_env_when_called_then_uuid_generated(self, tmp_path):
        db_path = tmp_path / "usage.db"
        with patch.dict("os.environ", {"AIDO_USAGE_DB_PATH": str(db_path)}, clear=False):
            record_research_run(
                state={"research_prompt": "test"},
                token_log=[],
            )

        conn = sqlite3.connect(str(db_path))
        run = conn.execute("SELECT run_id FROM runs").fetchone()
        assert run is not None
        run_id = run[0]
        # UUID4 format: 8-4-4-4-12 hex chars
        assert len(run_id) == 36
        assert run_id.count("-") == 4
        conn.close()


class TestUsageDbMigrationAndProjectRoot:
    def test_schema_created_on_first_record(self, tmp_path):
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=str(db_path))
        backend.record_run(_make_record())
        conn = sqlite3.connect(str(db_path))
        cols = [r[1] for r in conn.execute("PRAGMA table_info(runs)").fetchall()]
        assert "run_id" in cols
        assert "project_root" in cols
        conn.close()

    def test_project_root_stored_in_record(self, tmp_path):
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=str(db_path))
        record = build_run_record(
            run_id="proj-test",
            prompt="test",
            depth="standard",
            backend="api",
            jira_key=None,
            report_path="",
            started_at=0.0,
            completed_at=1.0,
            token_log=[],
            project_root="/home/user/projects/aido",
        )
        backend.record_run(record)
        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT project_root FROM runs WHERE run_id = 'proj-test'").fetchone()
        assert row[0] == "/home/user/projects/aido"
        conn.close()

    def test_project_root_from_env_in_record_research_run(self, tmp_path):
        db_path = tmp_path / "usage.db"
        with patch.dict(
            "os.environ",
            {
                "AIDO_USAGE_DB_PATH": str(db_path),
                "AIDO_PROJECT_ROOT": "/projects/aido",
                "AIDO_USAGE_BACKEND": "local",
            },
            clear=False,
        ):
            record_research_run(state={"research_prompt": "test"}, token_log=[])

        conn = sqlite3.connect(str(db_path))
        row = conn.execute("SELECT project_root FROM runs").fetchone()
        assert row[0] == "/projects/aido"
        conn.close()

    def test_idempotent_schema_creation(self, tmp_path):
        """Writing to the same DB twice does not duplicate rows or fail."""
        db_path = tmp_path / "usage.db"
        backend = LocalSQLiteBackend(db_path=str(db_path))
        backend.record_run(_make_record())
        # Second backend init against existing DB — must not fail
        backend2 = LocalSQLiteBackend(db_path=str(db_path))
        backend2.record_run(_make_record(run_id="run-002"))
        conn = sqlite3.connect(str(db_path))
        count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        assert count == 2
        conn.close()


@pytest.fixture(autouse=True)
def _configured_billing_policy(configured_machine_profiles):
    """Tests select a billing policy explicitly rather than relying on host names."""
