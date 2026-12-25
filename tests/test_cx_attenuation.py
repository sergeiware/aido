from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from aido.cx_attenuation import (
    CxAttenuationError,
    get_cx_attenuation_evidence,
    parse_cx_attenuation_attestation,
)


def _line(**overrides: object) -> str:
    payload = {
        "adapter": "bwrap",
        "policy_version": "cx-aido-attenuation/1",
        "result": "pass",
        "route": "oauth",
        **overrides,
    }
    return f"cx-aido-attestation:{json.dumps(payload, separators=(',', ':'))}\n"


def test_parser_returns_immutable_validated_evidence() -> None:
    evidence = parse_cx_attenuation_attestation(_line(), returncode=0)

    assert evidence.policy_version == "cx-aido-attenuation/1"
    assert evidence.adapter == "bwrap"
    assert evidence.route == "oauth"
    assert evidence.result == "pass"
    with pytest.raises(AttributeError):
        evidence.route = "azure"  # type: ignore[misc]


@pytest.mark.parametrize(
    "stderr,returncode",
    [
        ("", 0),
        (_line() + _line(), 0),
        ("cx-aido-attestation:not-json\n", 0),
        (
            (
                'cx-aido-attestation:{"adapter":"bwrap","adapter":"bwrap",'
                '"policy_version":"cx-aido-attenuation/1","result":"pass","route":"oauth"}\n'
            ),
            0,
        ),
        (_line(extra="value"), 0),
        (_line(result="refusal"), 0),
        (_line(adapter="seatbelt"), 0),
        (_line(route="unknown"), 0),
        (_line(policy_version="cx-aido-attenuation/2"), 0),
        (_line(), 4),
    ],
)
def test_parser_rejects_absent_duplicate_malformed_extra_or_unsupported_evidence(
    stderr: str, returncode: int
) -> None:
    with pytest.raises(CxAttenuationError):
        parse_cx_attenuation_attestation(stderr, returncode=returncode)


def test_provider_runs_the_closed_verify_command(tmp_path: Path) -> None:
    seen: list[object] = []

    def runner(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.extend((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "", _line(route="azure"))

    evidence = get_cx_attenuation_evidence(tmp_path, runner=runner)

    assert evidence.route == "azure"
    assert seen[0] == ["cx", "--aido-attenuated", "verify", "-C", str(tmp_path.resolve())]
    assert seen[1] == {
        "cwd": tmp_path.resolve(),
        "capture_output": True,
        "check": False,
        "text": True,
    }


def test_provider_redacts_execution_failures(tmp_path: Path) -> None:
    def runner(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 4, "secret stdout", _line(result="refusal"))

    with pytest.raises(CxAttenuationError) as excinfo:
        get_cx_attenuation_evidence(tmp_path, runner=runner)
    assert "secret" not in str(excinfo.value)
