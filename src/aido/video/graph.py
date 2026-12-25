"""LangGraph sub-graph for aido video analysis."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from aido.video.nodes.env_validate import VideoConfig, validate_video_config
from aido.video.nodes.local_cv import run_local_cv
from aido.video.nodes.local_ocr import run_local_ocr
from aido.video.nodes.output_writer import write_output


def _node_env_validate(state: dict[str, Any]) -> dict[str, Any]:
    cfg = state["_config"]
    validate_video_config(cfg)
    return state


def _node_local_cv(state: dict[str, Any]) -> dict[str, Any]:
    cfg = state["_config"]
    scene_list = run_local_cv(
        video_path=state["file_path"],
        scene_detector=cfg.scene_detector,
        threshold=cfg.threshold,
    )
    return {**state, "scene_list": scene_list}


def _node_local_ocr(state: dict[str, Any]) -> dict[str, Any]:
    cfg = state["_config"]
    scene_list = run_local_ocr(
        scene_list=state["scene_list"],
        ocr_engine=cfg.ocr,
    )
    return {**state, "scene_list": scene_list}


def _node_output_writer_cv_only(state: dict[str, Any]) -> dict[str, Any]:
    cfg = state["_config"]
    result = write_output(
        video_path=state["file_path"],
        scenes=state["scene_list"],
        model_used="cv-only",
        llm_fallback=True,
        output_dir=cfg.output,
    )
    return {**state, "result": result}


def _node_llm_route(state: dict[str, Any]) -> dict[str, Any]:
    from aido.video.nodes.llm_route import run_llm_route

    cfg = state["_config"]
    result = run_llm_route(
        file_path=state["file_path"],
        scene_list=state["scene_list"],
        prompt=state["prompt"],
        model=cfg.model,
        use_paid_tier=cfg.use_paid_tier,
        check_only=cfg.check_only,
        output_dir=cfg.output,
    )
    return {**state, "result": result}


def _route_after_validate(state: dict[str, Any]) -> str:
    return "local_cv"


def _route_after_ocr(state: dict[str, Any]) -> str:
    cfg = state["_config"]
    return "output_writer_cv_only" if cfg.cv_only else "llm_route"


def build_video_graph() -> Any:
    """Build and compile the full aido video LangGraph sub-graph."""
    graph = StateGraph(dict)

    graph.add_node("env_validate", _node_env_validate)
    graph.add_node("local_cv", _node_local_cv)
    graph.add_node("local_ocr", _node_local_ocr)
    graph.add_node("output_writer_cv_only", _node_output_writer_cv_only)
    graph.add_node("llm_route", _node_llm_route)

    graph.set_entry_point("env_validate")
    graph.add_edge("env_validate", "local_cv")
    graph.add_edge("local_cv", "local_ocr")
    graph.add_conditional_edges(
        "local_ocr",
        _route_after_ocr,
        {
            "output_writer_cv_only": "output_writer_cv_only",
            "llm_route": "llm_route",
        },
    )
    graph.add_edge("output_writer_cv_only", END)
    graph.add_edge("llm_route", END)

    return graph.compile()


def run_video_analysis(
    file_path: str,
    config: VideoConfig,
    prompt: str = "Describe the UI flow and validate expected states",
) -> dict[str, Any]:
    """Run the full aido video analysis pipeline. Returns final graph state."""
    graph = build_video_graph()
    initial_state = {
        "file_path": file_path,
        "prompt": prompt,
        "scene_list": [],
        "result": None,
        "_config": config,
    }
    return graph.invoke(initial_state)
