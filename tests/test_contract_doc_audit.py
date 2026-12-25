"""Tests for the doc-audit validating contract (TASK-0 T-3.1).

The first validating contract: a real Tier-1 deterministic verifier (`aido
validate-doc`) gates autonomy. A valid target passes → autonomous progression; an
invalid target fails → recorded in the RunTrace and routed to the human gate. The
executor (the "fix the doc" act) needs live Claude, so these tests drive the
verifier path against the real `aido validate-doc` CLI with no LLM.
"""

from __future__ import annotations

from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from aido.loop_config import LoopDefinition
from aido.loop_contract import parse_contract, validate_contract
from aido.nodes.verifier import make_verifier_node
from aido.run_trace import RunTrace, ensure_schema, new_run_id

_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "contracts" / "doc-audit.md"

_VALID_DOC = (
    '---\ntitle: x\ncategory: spec\ntags: [x]\nstatus: draft\nsource: "t"\n'
    'template_version: "spec-1.0.0"\n---\n'
    "# X\n"
    '<!-- doc:region name="overview" kind="replaceable" -->\nhi\n'
    '<!-- /doc:region name="overview" -->\n'
    '<!-- doc:region name="spec" kind="replaceable" -->\nbody\n'
    '<!-- /doc:region name="spec" -->\n'
    '<!-- doc:region name="approval_log" kind="append_only" -->\n\n'
    '<!-- /doc:region name="approval_log" -->\n'
)

# category=design + an unclosed region marker → MissingClosingMarker ERROR.
_INVALID_DOC = (
    '---\ntitle: x\ncategory: design\ntemplate_version: "design-1.0.0"\n---\n'
    '# Bad\n<!-- doc:region name="overview" kind="replaceable" -->\nno close\n'
)


def _trace():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return RunTrace(engine)


def _run_verifier(target_path: str):
    """Build + run the doc-audit verifier against a concrete target doc."""
    definition = LoopDefinition(
        task="audit doc",
        verifier_kind="deterministic",
        verifier_command=f"aido validate-doc {target_path}",
        gate_policy="auto",
    )
    trace = _trace()
    run_id = new_run_id()
    trace.start_run(run_id, "loop.contract")
    node = make_verifier_node(definition, trace=trace)
    update = node({"run_id": run_id})
    return trace, run_id, update["verifier"]


def test_doc_audit_contract_passes_ambiguity_gate():
    contract = parse_contract(_CONTRACT_PATH.read_text())
    result = validate_contract(contract)
    assert result.ok, result.problems
    assert contract.verifier_kind == "deterministic"
    assert contract.exit_criteria[0].is_machine_checkable


def test_valid_target_passes_and_stays_autonomous(tmp_path):
    doc = tmp_path / "good.md"
    doc.write_text(_VALID_DOC)
    trace, run_id, verifier = _run_verifier(str(doc))
    assert verifier["verdict"] == "pass"
    assert verifier["gate_policy"] == "auto"  # Tier-1 pass → autonomous
    kinds = [e.obs_type for e in trace.get_events(run_id)]
    assert "verifier" in kinds and "autonomy_decision" in kinds


def test_invalid_target_fails_and_records(tmp_path):
    doc = tmp_path / "bad.md"
    doc.write_text(_INVALID_DOC)
    trace, run_id, verifier = _run_verifier(str(doc))
    assert verifier["verdict"] == "fail"  # validate-doc exits 1 → Tier-1 fail
    # T-0A.1: Tier-1 evidence is now a per-criterion "checks" list (even for a
    # single verifier_command), so the single result lives at checks[0].
    assert verifier["evidence"]["checks"][0]["exit_code"] == 1
    # the failure is recorded in the trace
    verifier_events = [e for e in trace.get_events(run_id) if e.obs_type == "verifier"]
    assert verifier_events and verifier_events[0].attributes["verdict"] == "fail"
