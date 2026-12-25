"""Phase-5 cross-family analyst contracts."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from aido.analyzer.cross_run import CrossRunBatchError, run_nightly_batch
from aido.analyzer.generative import Candidate, make_analyst
from aido.analyzer.shadow import run_shadow_comparison
from aido.analyzer.sweep import run_sweep
from aido.backends.turn import BackgroundReapError, TurnResponse
from aido.families import Family
from aido.research.backends import UnsupportedOperationError

EVENTS = [
    {
        "event_id": "event-1",
        "run_id": "run-1",
        "source": "runtrace",
        "type": "node",
        "ts": datetime(2026, 8, 3, tzinfo=UTC),
    }
]


def _candidate(description: str = "candidate") -> dict[str, object]:
    return {
        "description": description,
        "stated_severity": "must_fix",
        "stated_confidence": 0.9,
        "evidence_event_ids": ["event-1"],
        "evidence_run_ids": ["run-1"],
        "fingerprint": description,
    }


def test_analyst_factory_binds_claude_or_codex_only_at_authorized_boundary():
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse(
            "",
            request.model,
            target.family,
            "fake",
            True,
            parsed=[_candidate(target.family.value)],
        )

    claude = make_analyst(invoke, Family.CLAUDE)
    codex = make_analyst(invoke, Family.CODEX)

    assert [candidate.description for candidate in claude(EVENTS)] == ["claude"]
    assert [candidate.description for candidate in codex(EVENTS)] == ["codex"]
    assert [target.family for target, _ in calls] == [Family.CLAUDE, Family.CODEX]
    for analyst in (claude, codex):
        public = [name.lower() for name in dir(analyst) if not name.startswith("_")]
        assert not any(
            forbidden in name
            for name in public
            for forbidden in ("dispatcher", "adapter", "grant", "credential")
        )


def test_analyst_factory_uses_structured_output_capability_not_family_name(monkeypatch):
    from aido.research.backends import ModelCapabilities

    monkeypatch.setattr(
        ModelCapabilities,
        "for_family",
        classmethod(lambda cls, family: cls(supports_structured_output=False)),
    )

    with pytest.raises(UnsupportedOperationError, match="gemini"):
        make_analyst(lambda target, request: pytest.fail("must not invoke"), Family.GEMINI)


def test_codex_analyst_candidates_still_pass_the_shared_rederivability_gate():
    analyst = make_analyst(
        lambda target, request: TurnResponse(
            "",
            request.model,
            target.family,
            "fake",
            True,
            parsed=[{**_candidate(), "evidence_event_ids": ["missing-event"]}],
        ),
        Family.CODEX,
    )

    assert run_sweep(EVENTS, analyst=analyst) == []


def test_reaped_codex_analyst_aborts_nightly_sweep_without_persisting(caplog):
    class Repository:
        def __init__(self):
            self.persisted = []

        def load_watermark(self):
            from aido.analyzer.cross_run import Watermark

            return Watermark()

        def terminal_runs(self):
            return []

        def has_events(self, run_id):
            return True

        def ingest(self, run_id):
            pytest.fail("no runs should be ingested")

        def load_events(self):
            return EVENTS

        def persist_and_advance(self, findings, watermark, *, sweep_id):
            self.persisted.append((findings, watermark, sweep_id))

    analyst = make_analyst(
        lambda target, request: (_ for _ in ()).throw(BackgroundReapError("reaped cx")),
        Family.CODEX,
    )
    repository = Repository()

    with pytest.raises(CrossRunBatchError, match="nightly"), caplog.at_level("ERROR"):
        run_nightly_batch(repository=repository, analyst=analyst, now=EVENTS[0]["ts"])

    assert repository.persisted == []
    assert "analyzer judge call reaped" in caplog.text


def test_healthy_codex_analyst_persists_its_completed_sweep():
    class Repository:
        def __init__(self):
            self.persisted = []

        def load_watermark(self):
            from aido.analyzer.cross_run import Watermark

            return Watermark()

        def terminal_runs(self):
            return []

        def has_events(self, run_id):
            return True

        def ingest(self, run_id):
            pytest.fail("no runs should be ingested")

        def load_events(self):
            return EVENTS

        def persist_and_advance(self, findings, watermark, *, sweep_id):
            self.persisted.append((findings, watermark, sweep_id))

    analyst = make_analyst(
        lambda target, request: TurnResponse(
            "", request.model, target.family, "fake", True, parsed=[_candidate()]
        ),
        Family.CODEX,
    )
    repository = Repository()

    run_nightly_batch(repository=repository, analyst=analyst, now=EVENTS[0]["ts"])

    assert len(repository.persisted) == 1
    assert [finding.title for finding in repository.persisted[0][0]] == ["candidate"]


def test_per_sweep_judge_call_cap_stops_before_the_next_judge():
    calls = []

    def analyst(events):
        calls.append(events)
        return [Candidate("bounded", "advisory", 0.8, evidence_event_ids=("event-1",))]

    findings = run_sweep(EVENTS, analysts=(analyst, analyst), judge_call_cap=1)

    assert len(calls) == 1
    assert len(findings) == 1


def test_shadow_comparison_records_both_families_without_filing():
    def invoke(target, request):
        return TurnResponse(
            "",
            request.model,
            target.family,
            "fake",
            True,
            parsed=[_candidate(target.family.value)],
        )

    records = run_shadow_comparison(
        EVENTS,
        {
            Family.CLAUDE: make_analyst(invoke, Family.CLAUDE),
            Family.CODEX: make_analyst(invoke, Family.CODEX),
        },
        rubric="verifier_failure_cluster",
    )

    assert set(records) == {Family.CLAUDE, Family.CODEX}
    assert [record.description for record in records[Family.CLAUDE]] == ["claude"]
    assert [record.description for record in records[Family.CODEX]] == ["codex"]
    assert all(
        not hasattr(record, "triage_entry")
        for family_records in records.values()
        for record in family_records
    )
