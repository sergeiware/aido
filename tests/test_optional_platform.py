"""Public installs report optional integration requirements at feature entry points."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from aido import graphs, substrate_domains
from aido.analyzer import cross_run, domain, ingest, trigger
from aido.optional_deps import MissingPlatformError, require_platform


@pytest.fixture
def without_platform(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AIDO_PROJECT_ROOT", raising=False)
    monkeypatch.setenv("PROJECTS_DIR", str(tmp_path))


@pytest.fixture
def configured_package(without_platform, monkeypatch, request, tmp_path):
    config = tmp_path / ".aido" / "config.yaml"
    config.parent.mkdir()
    name = f"integration_fixture_{request.node.name}"
    config.write_text(f"platform:\n  module: {name}\n", encoding="utf-8")
    package = tmp_path / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    return package


def assert_actionable(message, feature):
    assert feature in message
    assert "requires the optional platform integration package" in message
    assert "Set platform.module in .aido/config.yaml" in message


@pytest.mark.parametrize(
    ("entry", "feature"),
    [
        (substrate_domains.register_domains, "substrate domain registration"),
        (substrate_domains._build_specs, "substrate domain registration"),
        (substrate_domains._register_loop_distilled_projection, "substrate domain registration"),
        (domain.register_analyzer_domain, "analyzer domain registration"),
        (domain.analyzer_spec, "substrate domain registration"),
        (lambda: ingest.load_telemetry(object(), object()), "analyzer ingestion"),
        (
            lambda: ingest.ingest_telemetry(object(), object(), object()),
            "analyzer ingestion",
        ),
        (lambda: ingest.write_events(object(), [{"event_id": "e"}]), "analyzer ingestion"),
        (lambda: trigger.run_analyzer_pass("run", object()), "per-run analyzer"),
    ],
)
def test_required_features_fail_clearly(without_platform, entry, feature):
    with pytest.raises(MissingPlatformError) as exc:
        entry()
    assert_actionable(str(exc.value), feature)


def test_ingest_run_reports_requirement(without_platform, monkeypatch):
    from aido.run_trace import RunTrace

    observation = SimpleNamespace(
        run_id="run",
        doc_id=None,
        obs_type="span",
        name="test",
        attributes={},
        dotted_order="1",
        ts=None,
    )
    monkeypatch.setattr(RunTrace, "__init__", lambda self, *a, **kw: None)
    monkeypatch.setattr(RunTrace, "get_events", lambda self, run_id: [observation])
    with pytest.raises(MissingPlatformError) as exc:
        ingest.ingest_run(object(), "run")
    assert_actionable(str(exc.value), "analyzer ingestion")


def test_checkpoint_bootstrap_refuses_before_connect(without_platform, monkeypatch):
    monkeypatch.setattr("aido.db_engine.resolve_admin_url", lambda: "postgresql://unused/db")
    connect = Mock(side_effect=AssertionError("must not connect"))
    monkeypatch.setattr("psycopg.connect", connect)
    with pytest.raises(MissingPlatformError) as exc:
        graphs.bootstrap_checkpoints_schema()
    assert_actionable(str(exc.value), "checkpoint schema bootstrap")
    connect.assert_not_called()


@pytest.mark.parametrize(
    ("method", "args", "kwargs"),
    [
        ("load_watermark", (), {}),
        ("terminal_runs", (), {}),
        ("has_events", ("run",), {}),
        ("load_events", (), {}),
        ("persist_and_advance", ([], cross_run.Watermark()), {"sweep_id": "sweep"}),
    ],
)
def test_live_cross_run_access_reports_requirement(without_platform, method, args, kwargs):
    repository = cross_run.LiveCrossRunRepository(object(), object(), object())
    with pytest.raises(MissingPlatformError) as exc:
        getattr(repository, method)(*args, **kwargs)
    assert_actionable(str(exc.value), "nightly cross-run analyzer")


def test_recurrence_persistence_reports_requirement(without_platform):
    # An existing matching recommendation exercises the update predicate import.
    from aido.analyzer.deterministic import MUST_FIX, Finding
    from aido.analyzer.recommendations import FindingOccurrence, cluster_finding

    finding = Finding(
        metric="test",
        severity=MUST_FIX,
        confidence=1.0,
        fingerprint="test",
        title="test",
        evidence={},
    )
    occurrence = FindingOccurrence(
        finding_id="old",
        sweep_id="old",
        run_id="run",
        doc_id=None,
        tier="deterministic",
        raw_severity=finding.severity,
        raw_confidence=finding.confidence,
        fingerprint=finding.fingerprint,
        evidence={},
        recommendation_id=None,
        created_at=trigger._utcnow(),
    )
    recommendation = cluster_finding(occurrence, [], title="test", rubric="test").recommendation
    transaction = Mock()
    transaction.select_rows.return_value = [trigger._recommendation_row(recommendation)]
    with pytest.raises(MissingPlatformError) as exc:
        trigger.persist_findings(transaction, [finding], sweep_id="new", run_id="run")
    assert_actionable(str(exc.value), "per-run analyzer")


def test_background_analyzer_degrades_with_one_notice(without_platform, caplog):
    class InlineThread:
        def __init__(self, *, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    trigger.enqueue_analyzer_pass("run", object(), thread_factory=InlineThread)
    assert len(caplog.records) == 1
    assert "skipped" in caplog.text
    assert_actionable(caplog.text, "per-run analyzer")
    assert caplog.records[0].exc_info is None


@pytest.mark.parametrize("handles", [False, True])
def test_nightly_batch_wraps_requirement_with_one_notice(without_platform, caplog, handles):
    kwargs = {"analyzer_handle": object(), "loop_handle": object()} if handles else {}
    with pytest.raises(cross_run.CrossRunBatchError) as exc:
        cross_run.run_nightly_batch(object(), **kwargs)
    assert_actionable(str(exc.value), "nightly cross-run analyzer")
    assert len(caplog.records) == 1
    assert caplog.records[0].exc_info is None


def test_disk_guard_requires_opt_in(without_platform, monkeypatch):
    from aido.loop_retention import check_write_refusal

    monkeypatch.setenv("AIDO_DB_DSN", "postgresql://unused/db")
    check_write_refusal(None)
    monkeypatch.setenv("AIDO_PLATFORM_DATABASE_URL", "postgresql://unused/db")
    with pytest.raises(MissingPlatformError) as exc:
        check_write_refusal(None)
    assert_actionable(str(exc.value), "loop write-refusal guard")


def test_cli_bootstrap_exits_cleanly(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from aido.cli import main; main()",
            "db",
            "bootstrap",
        ],
        cwd=tmp_path,
        env={
            "PATH": os.defpath,
            "HOME": str(tmp_path),
            "AIDO_HOME": str(tmp_path),
            "AIDO_NO_DEP_CHECK": "1",
            "AIDO_PLATFORM_ADMIN_DATABASE_URL": "postgresql://unused/db",
            "LANGSMITH_TRACING": "false",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    output = result.stdout + result.stderr
    assert_actionable(output, "substrate domain registration")
    assert "Traceback" not in output


def test_helper_reports_missing_adapter_in_installed_package(configured_package):
    with pytest.raises(MissingPlatformError) as exc:
        require_platform("missing_adapter", feature="test adapter")
    assert_actionable(str(exc.value), "test adapter")


def test_helper_does_not_mask_broken_install(configured_package):
    (configured_package / "broken_adapter.py").write_text(
        "import missing_test_dependency\n", encoding="utf-8"
    )
    with pytest.raises(ModuleNotFoundError) as exc:
        require_platform("broken_adapter", feature="test")
    assert not isinstance(exc.value, MissingPlatformError)
    assert exc.value.name == "missing_test_dependency"
