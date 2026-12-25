"""Regression coverage for the Codex CLI turn adapter."""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

from aido.auth import AuthConfigError, AuthRoute, CallTarget, Operation
from aido.backends import _run_cli_turn
from aido.backends.turn import BackgroundReapError, TurnRequest, TurnResponse
from aido.families import Family


def _turn(request: TurnRequest, child_env: dict[str, str] | None = None):
    """Build a dispatcher-minted shape for isolated adapter tests."""
    from aido.dispatch import AuthorizedTurn

    turn = object.__new__(AuthorizedTurn)
    object.__setattr__(
        turn,
        "target",
        CallTarget(Family.CODEX, Operation.GENERAL, request.model, "cx"),
    )
    object.__setattr__(turn, "request", request)
    object.__setattr__(turn, "_route", AuthRoute.SUBSCRIPTION_OAUTH)
    object.__setattr__(turn, "_child_env", child_env or {"SAFE": "value"})
    object.__setattr__(turn, "_gemini_api_fallback", None)
    return turn


@pytest.fixture
def installed_profile(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    profile = tmp_path / "review.config.toml"
    profile.write_text("model = 'test'\n")
    monkeypatch.setattr(
        "aido.backends._adapters.codex_cli._codex_profile_path",
        lambda role: tmp_path / f"{role}.config.toml",
    )
    return profile


def test_codex_adapter_uses_cx_role_and_scrubs_openai_key(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend, _parse_codex_output
    from aido.tool_paths import cx_path

    del installed_profile
    request = TurnRequest(
        "answer precisely",
        "codex:review",
        system_prompt="system direction",
        timeout_s=47,
    )
    calls: list[dict] = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return TurnResponse("done", request.model, Family.CODEX, "codex:review", True)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")

    response = _CodexCLIBackend()._invoke(_turn(request, {"OPENAI_API_KEY": "forbidden"}))

    assert response.success
    assert calls == [
        {
            "command": [str(cx_path()), "review", "system direction\n\nanswer precisely"],
            "request": request,
            "family": Family.CODEX,
            "backend": "codex:review",
            "timeout_s": 47,
            "cwd": "/project",
            "env": {},
            "parse_output": _parse_codex_output,
        }
    ]


def test_codex_adapter_rejects_a_missing_role_profile_before_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend

    monkeypatch.setattr(
        "aido.backends._adapters.codex_cli._codex_profile_path",
        lambda role: tmp_path / f"{role}.config.toml",
    )
    monkeypatch.setattr(
        _run_cli_turn,
        "_run_cli_turn",
        lambda **kwargs: pytest.fail(f"cx should not run: {kwargs['command']!r}"),
    )

    with pytest.raises(RuntimeError, match=r"review\.config\.toml.*role profile"):
        _CodexCLIBackend()._invoke(_turn(TurnRequest("prompt", "codex:review")))


def test_codex_adapter_defaults_to_the_shared_turn_timeout(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend

    del installed_profile
    timeouts: list[int] = []

    def fake_run(**kwargs):
        timeouts.append(kwargs["timeout_s"])
        return TurnResponse("done", "codex:review", Family.CODEX, "codex:review", True)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")

    _CodexCLIBackend()._invoke(_turn(TurnRequest("prompt", "codex:review")))

    assert timeouts == [1800]


def test_codex_adapter_structured_output_uses_a_temp_schema_file(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.tool_paths import cx_path

    del installed_profile
    request = TurnRequest(
        "return candidates",
        "codex:review",
        output_schema={"type": "array", "items": {"type": "string"}},
    )
    calls: list[dict] = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        if kwargs["command"] == [str(cx_path()), "--help"]:
            return TurnResponse(
                "",
                request.model,
                Family.CODEX,
                "cx capability probe",
                False,
                error="usage: cx [--output-schema <file>]",
            )
        schema_path = Path(kwargs["command"][3])
        assert schema_path.is_file()
        assert json.loads(schema_path.read_text()) == request.output_schema
        return TurnResponse(
            '["candidate"]',
            request.model,
            Family.CODEX,
            "codex:review",
            True,
            parsed=["candidate"],
        )

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")

    response = _CodexCLIBackend()._invoke(_turn(request))

    assert response.parsed == ["candidate"]
    assert calls[1]["command"][:3] == [str(cx_path()), "review", "--output-schema"]
    assert calls[1]["command"][4:] == ["return candidates"]


def test_codex_adapter_rejects_schema_when_cx_lacks_passthrough(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.tool_paths import cx_path

    del installed_profile
    request = TurnRequest("return JSON", "codex:review", output_schema={"type": "object"})
    commands: list[list[str]] = []

    def fake_run(**kwargs):
        commands.append(kwargs["command"])
        return TurnResponse("usage: cx", request.model, Family.CODEX, "cx capability probe", False)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")

    with pytest.raises(RuntimeError, match=r"--output-schema passthrough"):
        _CodexCLIBackend()._invoke(_turn(request))

    assert commands == [[str(cx_path()), "--help"]]


def test_codex_adapter_preserves_timeout_from_capability_probe(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.backends.turn import TurnStopReason

    del installed_profile
    request = TurnRequest("return JSON", "codex:review", output_schema={"type": "object"})
    calls = []

    def fake_run(**kwargs):
        calls.append(kwargs["command"])
        return TurnResponse(
            "",
            request.model,
            Family.CODEX,
            "cx capability probe",
            False,
            stop_reason=TurnStopReason.TIMEOUT,
        )

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")

    response = _CodexCLIBackend()._invoke(_turn(request))
    assert response.stop_reason is TurnStopReason.TIMEOUT
    assert len(calls) == 1


def test_codex_adapter_rejects_schema_when_model_capability_is_disabled(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.research.backends import ModelCapabilities

    del installed_profile

    class UnstructuredCodexBackend(_CodexCLIBackend):
        @property
        def capabilities(self) -> ModelCapabilities:
            return ModelCapabilities(supports_thinking=True)

    monkeypatch.setattr(
        _run_cli_turn,
        "_run_cli_turn",
        lambda **kwargs: pytest.fail(f"cx should not run: {kwargs['command']!r}"),
    )

    with pytest.raises(RuntimeError, match="supports_structured_output"):
        UnstructuredCodexBackend()._invoke(
            _turn(TurnRequest("return JSON", "codex:review", output_schema={"type": "object"}))
        )


def test_codex_adapter_propagates_cx_reap_detection(
    monkeypatch: pytest.MonkeyPatch, installed_profile: Path
) -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend

    del installed_profile
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 143, "Reading additional input from stdin...\nTerminated: 15\n", ""
        ),
    )

    with pytest.raises(BackgroundReapError, match="exit 143"):
        _CodexCLIBackend()._invoke(_turn(TurnRequest("prompt", "codex:review")))


def test_codex_output_parser_populates_parsed_for_json() -> None:
    from aido.backends._adapters.codex_cli import _parse_codex_output

    parsed = _parse_codex_output('["candidate"]')
    assert parsed.content == '["candidate"]'
    assert parsed.parsed == ["candidate"]


def test_codex_capabilities_and_transport_registration() -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.model_registry import TRANSPORT_CAPABILITIES, backend_supports
    from aido.research.backends import ModelCapabilities

    assert _CodexCLIBackend().capabilities == ModelCapabilities(
        supports_thinking=True,
        supports_structured_output=True,
    )
    assert backend_supports("codex:research", "web_search") is True
    assert all(
        caps.web_search is False
        for role, caps in TRANSPORT_CAPABILITIES.items()
        if role.startswith("codex:") and role != "codex:research"
    )


def test_unregistered_codex_role_fails_loudly() -> None:
    from aido.backends._adapters.codex_cli import _CodexCLIBackend
    from aido.model_registry import backend_supports

    with pytest.raises(ValueError, match="codex:unregistered"):
        backend_supports("codex:unregistered", "web_search")
    with pytest.raises(ValueError, match="codex:unregistered"):
        _CodexCLIBackend()._invoke(_turn(TurnRequest("prompt", "codex:unregistered")))


def test_only_the_two_ratified_capability_containers_exist() -> None:
    root = Path(__file__).parents[1] / "src" / "aido"
    containers = set()
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        containers.update(
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name.endswith("Capabilities")
        )
    assert containers == {"ModelCapabilities", "TransportCapabilities"}


def test_source_has_no_direct_codex_exec_invocation() -> None:
    root = Path(__file__).parents[1] / "src"
    assert all(
        re.search(r"codex\s+exec", path.read_text(), flags=re.IGNORECASE) is None
        for path in root.rglob("*.py")
    )


def test_codex_resolver_refusal_never_invokes_the_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aido.dispatch import Dispatcher, build_authorized_invoke

    calls: list[object] = []

    class SpyAdapter:
        def _invoke(self, turn):
            calls.append(turn)
            return TurnResponse("", "codex:review", Family.CODEX, "spy", True)

    def refuse(*args, **kwargs):
        del args, kwargs
        raise AuthConfigError("Codex is unavailable")

    monkeypatch.setattr("aido.auth.resolve_auth", refuse)
    invoke = build_authorized_invoke(Dispatcher({Family.CODEX: SpyAdapter()}))

    with pytest.raises(AuthConfigError, match="Codex is unavailable"):
        invoke(
            CallTarget(Family.CODEX, Operation.GENERAL, "codex:review", "cx"),
            TurnRequest("prompt", "codex:review"),
        )

    assert calls == []


def test_codex_preflight_refusal_happens_before_backend_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aido.graphs_research import _validate_config_contract

    checked: list[Family] = []
    backend_constructions: list[object] = []

    def refuse(family: Family, *, profile=None) -> None:
        del profile
        checked.append(family)
        raise AuthConfigError("Codex is unavailable")

    def make_backend(*args, **kwargs):
        del args, kwargs
        backend_constructions.append(object())
        raise AssertionError("preflight must stop before backend construction")

    monkeypatch.setattr("aido.auth.check_family_available", refuse)
    monkeypatch.setattr("aido.research.backends.make_backend", make_backend)
    state = {
        "research_config": {
            "stage1_workers": {"specs": [{"model": "codex:research", "retrieval": "native"}]}
        }
    }

    with pytest.raises(SystemExit, match="codex:research"):
        _validate_config_contract(state)

    assert checked == [Family.CODEX]
    assert backend_constructions == []
