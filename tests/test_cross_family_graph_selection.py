"""Phase-5 config-driven family selection contracts."""

from __future__ import annotations

import pytest

from aido.backends.turn import TurnResponse
from aido.families import Family
from aido.loop_config import LoopDefinition
from aido.loop_runner import make_iteration_node
from aido.nodes.critics import critic_node
from aido.nodes.verifier import make_verifier_node
from aido.research_config import resolve_spec_family


def test_research_critic_named_family_selects_that_adapter():
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        return TurnResponse(
            '{"perspective": "skeptic", "findings": []}',
            request.model,
            target.family,
            "fake",
            True,
        )

    result = critic_node(
        {
            "current_critic_spec": {
                "family": "codex",
                "model": "codex:review",
                "perspective": "skeptic",
            },
            "research_config": {},
            "research_prompt": "topic",
            "researcher_draft": "draft",
        },
        invoke=invoke,
    )

    assert result["critic_outputs"][0]["perspective"] == "skeptic"
    assert calls[0][0].family is Family.CODEX


def test_research_spec_without_family_resolves_family_from_its_model_alias():
    assert resolve_spec_family({"model": "codex:review"}) is Family.CODEX


def test_unregistered_graph_family_hard_errors_at_preflight_naming_the_family():
    from aido.graphs_research import _validate_config_contract

    with pytest.raises(SystemExit, match="unregistered"):
        _validate_config_contract(
            {
                "research_config": {
                    "stage1_workers": {"specs": [{"family": "unregistered", "model": "sonnet"}]},
                    "critics": {"specs": []},
                }
            }
        )


def test_loop_executor_and_cross_family_verifier_use_two_dispatch_targets(monkeypatch, tmp_path):
    fake_cx = tmp_path / "cx"
    fake_cx.write_text("")
    monkeypatch.setenv("AIDO_CX_PATH", str(fake_cx))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-oauth-token")
    calls = []

    def invoke(target, request):
        calls.append((target, request))
        content = "pass" if target.family is Family.CODEX else "executor result"
        return TurnResponse(content, request.model, target.family, "fake", True)

    definition = LoopDefinition(
        task="do work",
        model="sonnet",
        verifier_kind="llm_judge",
        verifier_family="codex",
        verifier_model="codex:review",
    )
    update = make_iteration_node(definition, invoke=invoke)({"run_id": "r", "payload": {}})

    assert update["done"] is True
    assert [target.family for target, _ in calls] == [Family.CLAUDE, Family.CODEX]


def test_verifier_family_failure_is_not_a_negative_verdict():
    definition = LoopDefinition(
        task="do work",
        verifier_kind="llm_judge",
        verifier_family="codex",
        verifier_model="codex:review",
    )
    verifier = make_verifier_node(
        definition,
        invoke=lambda target, request: TurnResponse(
            "", request.model, target.family, "fake", False, error="refused"
        ),
    )

    result = verifier({"run_id": "r"})["verifier"]

    assert result["verdict"] == "error"
    assert "verifier-family failure" in result["reason"]
    assert result["evidence"]["verifier_family"] == "codex"


def test_auto_workflow_binds_one_authorized_invoke_to_each_model_node(monkeypatch):
    from aido import graphs

    def authorized(target, request):
        return TurnResponse("", request.model, target.family, "fake", True)

    bound = []
    original_bind = graphs._bind_invoke

    def capture(node, invoke):
        bound.append(invoke)
        return original_bind(node, invoke)

    monkeypatch.setattr(graphs, "_bind_invoke", capture)
    graphs.build_implement_graph(invoke=authorized)

    assert bound
    assert all(invoke is authorized for invoke in bound)
