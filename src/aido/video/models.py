"""Data models for aido video analysis sub-graph."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SceneSegment:
    scene_id: int
    start_time: str  # "MM:SS.mmm"
    end_time: str
    keyframe_path: str  # temp path to extracted frame
    ocr_text: list[str] = field(default_factory=list)
    llm_semantic_analysis: str = ""
    expected_ui_present: bool | None = None  # None = not evaluated


@dataclass
class VideoValidationResult:
    video_path: str
    status: str  # "PASS" | "FAIL" | "PARTIAL" (Tier 2-only)
    llm_fallback: bool  # True if Tier 1 quota was exhausted
    scenes: list[SceneSegment]
    model_used: str  # "gemini-2.5-flash" | "cv-only" | etc.
    output_path: str  # path to written markdown report


@dataclass
class VideoAnalysisState:
    file_path: str
    prompt: str
    use_paid_tier: bool
    cv_only: bool
    scene_list: list[SceneSegment] = field(default_factory=list)
    result: VideoValidationResult | None = None
