from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from aido.audit_findings import TaxonomyPredicate, TaxonomyRepository
from aido.checkpoint_request import is_usage_outlier
from aido.cx_attenuation import parse_cx_attenuation_attestation
from aido.cx_audit_transport import CxAuditTransport, CxAuditTransportError, usage_from_jsonl

_ATTESTATION = (
    'cx-aido-attestation:{"adapter":"bwrap","policy_version":'
    '"cx-aido-attenuation/1","result":"pass","route":"oauth"}\n'
)


def _evidence():
    return parse_cx_attenuation_attestation(_ATTESTATION, returncode=0)


def _taxonomy() -> TaxonomyRepository:
    return TaxonomyRepository(
        {
            "1.0.0": (
                {"missing"},
                [
                    TaxonomyPredicate(
                        1,
                        "missing",
                        "OBSERVED_EFFECT_EQUALS",
                        {"observed_effect": "MISSING_BEHAVIOR"},
                    )
                ],
            )
        }
    )


def test_transport_refuses_malformed_or_contradictory_actor_result(tmp_path: Path) -> None:
    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, '{"type":"agent_message","text":"{}"}\n', _ATTESTATION
        )

    transport = CxAuditTransport(
        worktree=tmp_path,
        audit_document=tmp_path / "audit.md",
        taxonomy=_taxonomy(),
        attenuation=_evidence(),
        max_tokens_per_turn=200_000,
        runner=runner,
    )
    with pytest.raises(CxAuditTransportError):
        transport.fixer(model="model", profile="high", brief="brief")


def test_fixer_uses_fixed_cx_argv_and_preserves_usage_boundary(tmp_path: Path) -> None:
    seen: list[str] = []
    envelope = {
        "schema_version": "aido-actor-result/1",
        "actor": "fixer",
        "success": True,
        "refusal_reason": None,
        "findings": [],
        "unclassified": False,
        "taxonomy_version": "1.0.0",
    }

    def runner(argv, **_kwargs):
        seen.extend(argv)
        return subprocess.CompletedProcess(
            argv,
            0,
            "\n".join(
                (
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {
                                "input_tokens": 1,
                                "output_tokens": 200_000,
                                "reasoning_output_tokens": 3,
                            },
                        }
                    ),
                    json.dumps({"type": "agent_message", "text": json.dumps(envelope)}),
                )
            ),
            _ATTESTATION,
        )

    transport = CxAuditTransport(
        worktree=tmp_path,
        audit_document=tmp_path / "audit.md",
        taxonomy=_taxonomy(),
        attenuation=_evidence(),
        max_tokens_per_turn=200_000,
        runner=runner,
    )
    result = transport.fixer(model="model", profile="high", brief="brief")
    assert seen[:6] == [
        "cx",
        "--aido-attenuated",
        "implement",
        "-C",
        str(tmp_path.resolve()),
        "--json",
    ]
    assert "--config-override" not in seen
    assert result.usage.reasoning_output_tokens == 3
    assert not is_usage_outlier(result.usage)


def test_fixer_rejects_completed_turn_exceeding_configured_token_ceiling(tmp_path: Path) -> None:
    envelope = {
        "schema_version": "aido-actor-result/1",
        "actor": "fixer",
        "success": True,
        "refusal_reason": None,
        "findings": [],
        "unclassified": False,
        "taxonomy_version": "1.0.0",
    }

    def runner(argv, **_kwargs):
        return subprocess.CompletedProcess(
            argv,
            0,
            "\n".join(
                (
                    json.dumps(
                        {
                            "type": "turn.completed",
                            "usage": {"input_tokens": 1, "output_tokens": 13},
                        }
                    ),
                    json.dumps({"type": "agent_message", "text": json.dumps(envelope)}),
                )
            ),
            _ATTESTATION,
        )

    transport = CxAuditTransport(
        worktree=tmp_path,
        audit_document=tmp_path / "audit.md",
        taxonomy=_taxonomy(),
        attenuation=_evidence(),
        max_tokens_per_turn=12,
        runner=runner,
    )

    with pytest.raises(CxAuditTransportError, match="output-token ceiling"):
        transport.fixer(model="model", profile="high", brief="brief")


def test_usage_marks_malformed_data_unavailable_and_strict_outlier_boundary() -> None:
    unavailable = usage_from_jsonl(
        [{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": -1}}], 1.0
    )
    assert unavailable.availability == "UNAVAILABLE"
    assert not is_usage_outlier(unavailable)
    assert is_usage_outlier(
        usage_from_jsonl(
            [{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 200_001}}],
            1.0,
        )
    )


def test_transport_preserves_local_checker_and_stop_once_on_failure(tmp_path: Path) -> None:
    transport = CxAuditTransport(
        worktree=tmp_path,
        audit_document=tmp_path / "audit.md",
        taxonomy=_taxonomy(),
        attenuation=_evidence(),
        max_tokens_per_turn=1,
    )
    result = transport.checker(model="ignored", profile="ignored", required_checks=("false",))

    assert result.failures == ("false",)
    assert result.attestations[0].exit_code != 0
    transport.stop_children()
    transport.stop_children()
    assert transport._stopped is True


def test_actor_rejects_changed_attestation_before_parsing_stdout(tmp_path: Path) -> None:
    changed = _ATTESTATION.replace('"oauth"', '"azure"')

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, "not-jsonl", changed)

    transport = CxAuditTransport(
        worktree=tmp_path,
        audit_document=tmp_path / "audit.md",
        taxonomy=_taxonomy(),
        attenuation=_evidence(),
        max_tokens_per_turn=1,
        runner=runner,
    )

    with pytest.raises(CxAuditTransportError, match="stale"):
        transport.fixer(model="model", profile="high", brief="brief")
