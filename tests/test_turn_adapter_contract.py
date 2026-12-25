"""Shared behavioral contract for every production turn adapter."""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from aido.auth import AuthRoute, CallTarget, GrantMismatchError, Operation, resolve_auth
from aido.backends import _run_cli_turn
from aido.backends.turn import BackgroundReapError, TurnRequest, TurnResponse, TurnStopReason
from aido.dispatch import _REGISTERED_ADAPTER_FAMILIES, build_dispatcher
from aido.families import Family

_METERED_TRANSPORTS = frozenset({"_APIBackend", "_VertexBackend"})
_METERED_TRANSPORT_IMPORTERS = frozenset(
    {"build_dispatcher", "make_foundry_backend", "make_vertex_backend"}
)


@pytest.fixture(params=_REGISTERED_ADAPTER_FAMILIES)
def family_adapter(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr("aido.dispatch.check_family_available", lambda family, profile=None: None)
    profile = tmp_path / "review.config.toml"
    profile.write_text("model = 'test'\n")
    monkeypatch.setattr(
        "aido.backends._adapters.codex_cli._codex_profile_path",
        lambda role: profile,
    )
    dispatcher = build_dispatcher(profile="personal-cli")
    return request.param, dispatcher._Dispatcher__adapters[request.param]  # type: ignore[attr-defined]


def test_registered_adapter_runs_an_authorized_turn(
    family_adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[TurnRequest] = []

    def fake_run(**kwargs):
        turn = kwargs["request"]
        calls.append(turn)
        return TurnResponse("ok", turn.model, kwargs["family"], kwargs["backend"], True)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    family, adapter = family_adapter
    model = {
        Family.CLAUDE: "sonnet",
        Family.GEMINI: "flash",
        Family.CODEX: "codex:review",
    }[family]
    turn = object.__new__(__import__("aido.dispatch", fromlist=["AuthorizedTurn"]).AuthorizedTurn)
    object.__setattr__(turn, "target", CallTarget(family, Operation.GENERAL, model, "messages"))
    object.__setattr__(turn, "request", TurnRequest("prompt", model))
    object.__setattr__(turn, "_route", AuthRoute.SUBSCRIPTION_OAUTH)
    object.__setattr__(turn, "_child_env", {})
    response = adapter._invoke(turn)
    assert response.success
    assert response.family is family
    assert response.model == model
    assert calls == [turn.request]


def test_claude_adapter_lowers_budget_and_stage_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    from aido.backends._adapters.claude_cli import _ClaudeCLIBackend
    from aido.dispatch import AuthorizedTurn

    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        request = kwargs["request"]
        return TurnResponse("ok", request.model, Family.CLAUDE, "claude-code", True)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    turn = object.__new__(AuthorizedTurn)
    object.__setattr__(
        turn, "request", TurnRequest("prompt", "sonnet", timeout_s=0.2, max_budget_usd=0.01)
    )
    object.__setattr__(turn, "_child_env", {})
    _ClaudeCLIBackend()._invoke(turn)

    assert captured["timeout_s"] == 0.2
    assert captured["command"][-2:] == ["--max-budget-usd", "0.01"]


@pytest.mark.parametrize(
    ("returncode", "stdout", "stderr", "parsed", "reap_signature"),
    [
        (143, "", "", _run_cli_turn._ParsedCLIOutput(""), "exit 143"),
        (
            1,
            "",
            "Terminated: 15",
            _run_cli_turn._ParsedCLIOutput("partial", truncated=True),
            "Terminated: 15",
        ),
        (1, "model failure", "", _run_cli_turn._ParsedCLIOutput("model failure"), None),
        (143, "complete answer", "", _run_cli_turn._ParsedCLIOutput("complete answer"), None),
    ],
)
def test_run_cli_turn_distinguishes_reaps_from_ordinary_failures(
    monkeypatch: pytest.MonkeyPatch,
    returncode: int,
    stdout: str,
    stderr: str,
    parsed: _run_cli_turn._ParsedCLIOutput,
    reap_signature: str | None,
) -> None:
    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode, stdout, stderr),
    )
    if reap_signature is not None:
        with pytest.raises(BackgroundReapError) as exc_info:
            _run_cli_turn._run_cli_turn(
                command=["model-cli"],
                request=TurnRequest("prompt", "model"),
                family=Family.CLAUDE,
                backend="model-cli",
                timeout_s=1,
                cwd="/project",
                env={},
                parse_output=lambda output: parsed,
            )
        assert str(exc_info.value) == f"CLI child was reaped ({reap_signature})"
    else:
        response = _run_cli_turn._run_cli_turn(
            command=["model-cli"],
            request=TurnRequest("prompt", "model"),
            family=Family.CLAUDE,
            backend="model-cli",
            timeout_s=1,
            cwd="/project",
            env={},
            parse_output=lambda output: parsed,
        )
        assert response == TurnResponse(
            parsed.content,
            "model",
            Family.CLAUDE,
            "model-cli",
            False,
            error=f"Exit code {returncode}",
        )


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (subprocess.TimeoutExpired("model-cli", 1), "timed out (1s)"),
        (FileNotFoundError(), "executable not found: model-cli"),
    ],
)
def test_run_cli_turn_returns_a_failure_for_process_start_failures(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, expected: str
) -> None:
    def raise_failure(*args, **kwargs):
        del args, kwargs
        raise failure

    monkeypatch.setattr(_run_cli_turn.subprocess, "run", raise_failure)
    response = _run_cli_turn._run_cli_turn(
        command=["model-cli"],
        request=TurnRequest("prompt", "model"),
        family=Family.CLAUDE,
        backend="model-cli",
        timeout_s=1,
        cwd="/project",
        env={"PATH": "/bin"},
        parse_output=_run_cli_turn._ParsedCLIOutput,
    )
    assert response == TurnResponse(
        "",
        "model",
        Family.CLAUDE,
        "model-cli",
        False,
        f"model-cli {expected}",
        stop_reason=(
            TurnStopReason.TIMEOUT if isinstance(failure, subprocess.TimeoutExpired) else None
        ),
    )


def test_run_cli_turn_passes_attached_child_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def complete(*args, **kwargs):
        calls.append((args, kwargs))
        return subprocess.CompletedProcess(args[0], 0, "answer", "")

    monkeypatch.setattr(_run_cli_turn.subprocess, "run", complete)
    parsed_payload = {"raw": "answer"}
    response = _run_cli_turn._run_cli_turn(
        command=["model-cli", "--one"],
        request=TurnRequest("prompt", "model"),
        family=Family.CLAUDE,
        backend="model-cli",
        timeout_s=17,
        cwd="/project",
        env={"PATH": "/bin"},
        parse_output=lambda output: _run_cli_turn._ParsedCLIOutput(
            output, {"input": 2}, parsed_payload
        ),
    )
    assert response == TurnResponse(
        "answer",
        "model",
        Family.CLAUDE,
        "model-cli",
        True,
        usage={"input": 2},
        parsed=parsed_payload,
    )
    assert calls == [
        (
            (["model-cli", "--one"],),
            {
                "capture_output": True,
                "text": True,
                "timeout": 17,
                "stdin": subprocess.DEVNULL,
                "cwd": "/project",
                "env": {"PATH": "/bin"},
                "check": False,
            },
        )
    ]


@pytest.mark.parametrize("stdout", ["answer", ""])
def test_run_cli_turn_passes_exact_stdout_to_the_parser(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    parser_inputs: list[str] = []

    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout, ""),
    )

    def parse_output(output: str) -> _run_cli_turn._ParsedCLIOutput:
        parser_inputs.append(output)
        return _run_cli_turn._ParsedCLIOutput(output)

    response = _run_cli_turn._run_cli_turn(
        command=["model-cli"],
        request=TurnRequest("prompt", "model"),
        family=Family.CLAUDE,
        backend="model-cli",
        timeout_s=1,
        cwd="/project",
        env={},
        parse_output=parse_output,
    )
    assert parser_inputs == [stdout]
    assert response.content == stdout


def test_run_cli_turn_detects_a_reap_signature_in_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 1, "Terminated: 15", ""),
    )
    with pytest.raises(BackgroundReapError) as exc_info:
        _run_cli_turn._run_cli_turn(
            command=["model-cli"],
            request=TurnRequest("prompt", "model"),
            family=Family.CLAUDE,
            backend="model-cli",
            timeout_s=1,
            cwd="/project",
            env={},
            parse_output=lambda output: _run_cli_turn._ParsedCLIOutput("partial", truncated=True),
        )
    assert str(exc_info.value) == "CLI child was reaped (Terminated: 15)"


def test_run_cli_turn_preserves_failed_process_response_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed_payload = {"raw": "failed"}
    parsed = _run_cli_turn._ParsedCLIOutput("parsed failure", {"input": 2}, parsed_payload)
    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 2, "failed", "specific failure"
        ),
    )
    response = _run_cli_turn._run_cli_turn(
        command=["model-cli"],
        request=TurnRequest("prompt", "model"),
        family=Family.CLAUDE,
        backend="model-cli",
        timeout_s=1,
        cwd="/project",
        env={},
        parse_output=lambda output: parsed,
    )
    assert response == TurnResponse(
        "parsed failure",
        "model",
        Family.CLAUDE,
        "model-cli",
        False,
        "specific failure",
        {"input": 2},
        parsed_payload,
    )


@pytest.mark.parametrize(
    ("parsed", "expected"),
    [
        (
            _run_cli_turn._ParsedCLIOutput("partial", {"input": 2}, {"raw": "partial"}, True),
            TurnResponse(
                "partial",
                "model",
                Family.CLAUDE,
                "model-cli",
                True,
                usage={"input": 2},
                parsed={"raw": "partial"},
            ),
        ),
        (
            _run_cli_turn._ParsedCLIOutput("", {"input": 2}, {"raw": ""}, True),
            TurnResponse(
                "",
                "model",
                Family.CLAUDE,
                "model-cli",
                False,
                "model-cli stopped before returning content",
                {"input": 2},
                {"raw": ""},
            ),
        ),
    ],
)
def test_run_cli_turn_distinguishes_truncated_content_from_empty_output(
    monkeypatch: pytest.MonkeyPatch,
    parsed: _run_cli_turn._ParsedCLIOutput,
    expected: TurnResponse,
) -> None:
    monkeypatch.setattr(
        _run_cli_turn.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, parsed.content, ""),
    )
    response = _run_cli_turn._run_cli_turn(
        command=["model-cli"],
        request=TurnRequest("prompt", "model"),
        family=Family.CLAUDE,
        backend="model-cli",
        timeout_s=1,
        cwd="/project",
        env={},
        parse_output=lambda output: parsed,
    )
    assert response == expected


def test_concrete_adapters_are_imported_only_by_build_dispatcher() -> None:
    class AdapterImportVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.function_names: list[str] = []
            self.offenders: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.function_names.append(node.name)
            self.generic_visit(node)
            self.function_names.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            module = node.module or ""
            names = {alias.name for alias in node.names}
            if module.startswith("aido.backends._adapters") and self.function_names != [
                "build_dispatcher"
            ]:
                self.offenders.append(f"{node.module}:{node.lineno}")
            if (
                module == "aido.research.backends"
                and names & _METERED_TRANSPORTS
                and self.function_names != ["build_dispatcher"]
                and (
                    not self.function_names
                    or self.function_names[-1] not in _METERED_TRANSPORT_IMPORTERS
                )
            ):
                self.offenders.append(f"{node.module}:{node.lineno}")

    root = Path(__file__).parents[1] / "src" / "aido"
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        if "backends/_adapters" in path.as_posix():
            continue
        visitor = AdapterImportVisitor()
        visitor.visit(ast.parse(path.read_text()))
        offenders.extend(f"{path.relative_to(root)}:{entry}" for entry in visitor.offenders)
    assert offenders == []


def test_real_adapter_registry_refuses_before_adapter_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("aido.dispatch.check_family_available", lambda family, profile=None: None)
    monkeypatch.setattr("aido.auth.shutil.which", lambda name: "/bin/claude")
    dispatcher = build_dispatcher(profile="personal-cli")
    grant = resolve_auth(Family.CLAUDE, model="sonnet", endpoint="messages", profile="personal-cli")
    with pytest.raises(GrantMismatchError, match="grant does not authorize"):
        dispatcher.invoke(
            grant,
            CallTarget(Family.CLAUDE, Operation.GENERAL, "other", "messages"),
            TurnRequest("prompt", "other"),
        )


def test_gemini_adapter_consumes_only_dispatcher_resolved_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend
    from aido.dispatch import Dispatcher

    monkeypatch.setenv("GEMINI_API_KEY", "paid")
    monkeypatch.setattr("aido.auth.shutil.which", lambda name: "/bin/gemini")
    grant = resolve_auth(
        Family.GEMINI,
        Operation.GEMINI_INTERACTIONS,
        model="pro",
        endpoint="interactions",
        profile="personal-cli",
    )
    routes: list[AuthRoute] = []

    def fallback(credential, target, request, route):
        del credential, target, request
        routes.append(route)
        return lambda: TurnResponse("", "pro", Family.GEMINI, "test", False, "failed")

    monkeypatch.setattr("aido.dispatch._gemini_api_fallback", fallback)
    monkeypatch.setattr(
        _run_cli_turn,
        "_run_cli_turn",
        lambda **kwargs: TurnResponse("cli", "pro", Family.GEMINI, "gemini", True),
    )
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    response = Dispatcher({Family.GEMINI: _GeminiCLIBackend()}).invoke(
        grant,
        grant.target,
        TurnRequest("prompt", "pro"),
    )
    assert response.success
    assert routes == list(grant.routes)


def test_gemini_adapter_refuses_a_route_absent_from_a_grant_plan() -> None:
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend

    turn = object.__new__(__import__("aido.dispatch", fromlist=["AuthorizedTurn"]).AuthorizedTurn)
    object.__setattr__(
        turn, "target", CallTarget(Family.GEMINI, Operation.GENERAL, "pro", "messages")
    )
    object.__setattr__(turn, "request", TurnRequest("prompt", "pro"))
    object.__setattr__(turn, "_route", AuthRoute.PROVIDER)
    object.__setattr__(turn, "_child_env", {})
    object.__setattr__(turn, "_gemini_api_fallback", None)
    with pytest.raises(RuntimeError, match="absent from the authorized plan"):
        _GeminiCLIBackend()._invoke(turn)


@pytest.mark.parametrize(("timeout_s", "expected_timeout"), [(47, 47), (None, 1800)])
def test_gemini_adapter_passes_the_authorized_cli_plan_unchanged(
    monkeypatch: pytest.MonkeyPatch, timeout_s: int | None, expected_timeout: int
) -> None:
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend, _parse_gemini_output

    calls = []
    request = TurnRequest("exact prompt", "flash", timeout_s=timeout_s)
    turn = object.__new__(__import__("aido.dispatch", fromlist=["AuthorizedTurn"]).AuthorizedTurn)
    object.__setattr__(
        turn, "target", CallTarget(Family.GEMINI, Operation.GENERAL, "flash", "messages")
    )
    object.__setattr__(turn, "request", request)
    object.__setattr__(turn, "_route", AuthRoute.SUBSCRIPTION_OAUTH)
    object.__setattr__(turn, "_child_env", {"SAFE": "value"})
    object.__setattr__(turn, "_gemini_api_fallback", None)

    def fake_run(**kwargs):
        calls.append(kwargs)
        return TurnResponse("cli", request.model, Family.GEMINI, "gemini", True)

    monkeypatch.setattr(_run_cli_turn, "_run_cli_turn", fake_run)
    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    response = _GeminiCLIBackend()._invoke(turn)

    assert response == TurnResponse("cli", "flash", Family.GEMINI, "gemini", True)
    assert calls == [
        {
            "command": ["gemini", "-p", "exact prompt", "-o", "json", "--model", "flash"],
            "request": request,
            "family": Family.GEMINI,
            "backend": "gemini",
            "timeout_s": expected_timeout,
            "cwd": "/project",
            "env": {"SAFE": "value"},
            "parse_output": _parse_gemini_output,
        }
    ]


@pytest.mark.parametrize("model", ["flash", "pro"])
def test_gemini_cli_failure_never_falls_back_to_an_api_key(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    from aido.backends._adapters.gemini_cli import _GeminiCLIBackend

    monkeypatch.setattr("aido.cli_backends._require_aido_project_root", lambda: "/project")
    monkeypatch.setattr(
        _run_cli_turn,
        "_run_cli_turn",
        lambda **kwargs: TurnResponse("", model, Family.GEMINI, "gemini", False, "cli failed"),
    )
    callbacks = []
    turn = object.__new__(__import__("aido.dispatch", fromlist=["AuthorizedTurn"]).AuthorizedTurn)
    object.__setattr__(
        turn, "target", CallTarget(Family.GEMINI, Operation.GENERAL, model, "messages")
    )
    object.__setattr__(turn, "request", TurnRequest("prompt", model))
    object.__setattr__(turn, "_route", AuthRoute.SUBSCRIPTION_OAUTH)
    object.__setattr__(turn, "_child_env", {})

    def callback():
        callbacks.append(model)
        return TurnResponse("paid", model, Family.GEMINI, "gemini-api", True)

    object.__setattr__(turn, "_gemini_api_fallback", callback)
    response = _GeminiCLIBackend()._invoke(turn)
    assert callbacks == []
    assert response.success is False


def test_no_gemini_api_key_environment_read_exists_outside_the_resolver() -> None:
    root = Path(__file__).parents[1] / "src" / "aido"
    forbidden = {"GEMINI_API_KEY"}
    allowed_until_aido_z25l = {
        "video/nodes/env_validate.py",
        "video/nodes/llm_route.py",
    }
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        if path.name == "auth.py":
            continue
        if path.relative_to(root).as_posix() in allowed_until_aido_z25l:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            if not (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "environ"
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "os"
                and isinstance(node.args[0], ast.Constant)
                and node.args[0].value in forbidden
            ):
                continue
            offenders.append(f"{path.relative_to(root)}:{node.lineno}")
    assert offenders == []
