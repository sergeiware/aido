"""Tests for the filesystem-backed research loop contract.

The contract uses a deliberately bounded local-source exercise.  The research and
synthesis stages persist their verbose output as artifacts, while durable loop
state carries only paths to those artifacts.
"""

from __future__ import annotations

from pathlib import Path

import sqlalchemy as sa
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.pool import StaticPool

from aido.backends.turn import TurnResponse
from aido.cli_loop import run_contract_command, trace_command
from aido.loop_config import resolve_loop_definition
from aido.loop_contract import contract_to_knobs, parse_contract, validate_contract
from aido.nodes.research_contract import make_research_synthesis_executor
from aido.nodes.verifier import make_verifier_node
from aido.run_trace import RunTrace, ensure_schema, new_run_id

_CONTRACT_PATH = Path(__file__).resolve().parents[1] / "contracts" / "research-run.md"


def _engine():
    engine = sa.create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    ensure_schema(engine)
    return engine


def test_research_contract_runs_with_filesystem_references(tmp_path, _aido_home_isolation):
    """Research text is externalized before synthesis, never carried in state."""
    artifact_dir = tmp_path / "artifacts"
    synthesis_inputs: list[Path] = []

    def research(task: str) -> str:
        assert "loop_contract.py" in task
        return "Parser metadata: gate_policy and verifier_kind are loop knobs."

    def synthesize(research_ref: Path) -> str:
        synthesis_inputs.append(research_ref)
        return f"Summary: {research_ref.read_text()}"

    executor = make_research_synthesis_executor(
        artifact_dir=artifact_dir,
        research=research,
        synthesize=synthesize,
    )
    contract = parse_contract(_CONTRACT_PATH.read_text())
    definition = resolve_loop_definition(contract.goal, contract=contract_to_knobs(contract))
    trace_engine = _engine()
    # Research alone is incomplete; the LLM judge passes only after synthesis.
    verdicts = iter(("fail", "pass"))
    verifier = make_verifier_node(
        definition,
        trace=RunTrace(trace_engine),
        invoke=lambda target, request: TurnResponse(
            next(verdicts), request.model, target.family, "fake", True
        ),
    )
    final = run_contract_command(
        str(_CONTRACT_PATH),
        cli_overrides={"artifact_dir": str(artifact_dir)},
        engine=trace_engine,
        checkpointer=MemorySaver(),
        executor=executor,
        verifier=verifier,
    )

    refs = final["payload"]["artifact_refs"]
    research_path = Path(refs["research"])
    synthesis_path = Path(refs["synthesis"])
    assert research_path.read_text().startswith("Parser metadata")
    assert synthesis_path.read_text().startswith("Summary:")
    assert synthesis_inputs == [research_path]
    assert final["iteration"] == 2
    assert final["payload"]["verifier"]["verdict"] == "pass"
    assert list((_aido_home_isolation / "devflow-terminals").glob("*.json"))
    # The durable payload is the filesystem-as-bus manifest, not both documents.
    assert "Parser metadata" not in repr(final["payload"])
    assert "Summary:" not in repr(final["payload"])


def test_llm_judge_research_phase_forces_human_gate():
    contract = parse_contract(_CONTRACT_PATH.read_text())
    definition = resolve_loop_definition(contract.goal, contract=contract_to_knobs(contract))
    engine = _engine()
    trace = RunTrace(engine)
    run_id = trace.start_run(new_run_id(), "loop.contract")

    verifier = make_verifier_node(
        definition,
        trace=trace,
        invoke=lambda target, request: TurnResponse(
            "pass", request.model, target.family, "fake", True
        ),
    )({"run_id": run_id})["verifier"]

    assert definition.verifier_kind == "llm_judge"
    assert verifier["verdict"] == "pass"
    assert verifier["gate_policy"] == "human-gated"
    assert trace_command(run_id, engine=engine)["events"][1]["obs_type"] == "autonomy_decision"


def test_research_contract_is_a_valid_authored_contract():
    contract = parse_contract(_CONTRACT_PATH.read_text())
    validation = validate_contract(contract)

    assert validation.ok, validation.problems
    assert contract.knobs["artifact_dir"] == "artifacts/research-run"
    assert all(criterion.is_machine_checkable for criterion in contract.exit_criteria)
