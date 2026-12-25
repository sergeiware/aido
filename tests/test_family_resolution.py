from __future__ import annotations

import pytest

from aido.families import Family, UnknownModelFamilyError, resolve_family


@pytest.mark.parametrize(
    ("alias", "family"),
    [
        ("sonnet", Family.CLAUDE),
        ("gemini-3-flash-low", Family.GEMINI),
        ("deep-think", Family.GEMINI),
        ("deep-research", Family.GEMINI),
        ("codex:research", Family.CODEX),
        ("codex:review", Family.CODEX),
        ("codex:implement", Family.CODEX),
        ("codex:fix", Family.CODEX),
        ("codex:test", Family.CODEX),
    ],
)
def test_registered_aliases_resolve(alias: str, family: Family) -> None:
    assert resolve_family(alias) is family


def test_unknown_alias_fails_closed() -> None:
    with pytest.raises(UnknownModelFamilyError, match="unregistered-model"):
        resolve_family("unregistered-model")


def test_registered_api_marked_gemini_alias_resolves() -> None:
    assert resolve_family("api:gemini-3.1-pro-high") is Family.GEMINI


def test_critic_codex_alias_is_not_routed_to_claude() -> None:
    from aido.nodes.critics import CodexCriticRunner, _make_runner

    assert isinstance(_make_runner({"model": "codex:review"}), CodexCriticRunner)


def test_researcher_worker_codex_alias_is_not_routed_to_claude() -> None:
    from aido.backends.turn import TurnResponse
    from aido.nodes.researcher_worker import researcher_worker

    calls = []

    def invoke(target, request):
        calls.append(target)
        return TurnResponse("research", request.model, target.family, "fake", True)

    result = researcher_worker(  # type: ignore[arg-type]
        {"current_worker_spec": {"model": "codex:research"}, "research_prompt": "topic"},
        invoke=invoke,
    )
    assert result["researcher_draft"] == "research"
    assert calls[0].family is Family.CODEX


def test_research_graph_codex_alias_is_not_routed_to_claude() -> None:
    from aido.graphs_research import _dispatch_t10_researchers

    sends = _dispatch_t10_researchers(
        {"research_config": {"stage1_workers": {"specs": [{"model": "codex:research"}]}}}
    )
    assert sends[0].node == "researcher_worker"
