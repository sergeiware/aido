"""OutputWriter node — write markdown + JSON report from VideoValidationResult."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from aido.video.models import SceneSegment, VideoValidationResult


def _default_output_dir() -> Path:
    return Path.home() / ".local" / "state" / "aido" / "video-analysis"


def _compute_status(scenes: list[SceneSegment], llm_fallback: bool) -> str:
    if llm_fallback:
        return "PARTIAL"
    evaluated = [s for s in scenes if s.expected_ui_present is not None]
    if not evaluated:
        return "PARTIAL"
    return "PASS" if all(s.expected_ui_present for s in evaluated) else "FAIL"


def _render_markdown(result: VideoValidationResult) -> str:
    # Report frontmatter: a tz-aware UTC instant, so a report is unambiguous to
    # whoever reads it later regardless of the machine that produced it.
    ts = datetime.now(UTC).isoformat(timespec="seconds")
    lines = [
        "---",
        f"video_path: {result.video_path}",
        f"model: {result.model_used}",
        f"status: {result.status}",
        f"llm_fallback: {result.llm_fallback}",
        f"timestamp: {ts}",
        "---",
        "",
        f"# Video Analysis: {Path(result.video_path).name}",
        "",
        f"**Status:** {result.status}  ",
        f"**Model:** {result.model_used}  ",
        f"**LLM fallback:** {result.llm_fallback}",
        "",
    ]

    for scene in result.scenes:
        lines += [
            f"## Scene {scene.scene_id}",
            "",
            f"**Timestamp:** {scene.start_time} → {scene.end_time}  ",
            f"**Keyframe:** `{scene.keyframe_path}`",
            "",
        ]
        if scene.ocr_text:
            lines += ["**OCR text:**", ""]
            for txt in scene.ocr_text:
                lines.append(f"- {txt}")
            lines.append("")
        if scene.llm_semantic_analysis:
            lines += ["**LLM analysis:**", "", scene.llm_semantic_analysis, ""]
        if scene.expected_ui_present is not None:
            verdict = "PASS" if scene.expected_ui_present else "FAIL"
            lines += [f"**Result:** {verdict}", ""]

    return "\n".join(lines)


def write_output(
    video_path: str,
    scenes: list[SceneSegment],
    model_used: str,
    llm_fallback: bool,
    output_dir: str | None = None,
) -> VideoValidationResult:
    """Write markdown + JSON sidecar for the analysis result.

    Returns the populated VideoValidationResult with output_path set.
    """
    status = _compute_status(scenes, llm_fallback)

    out_dir = Path(output_dir) if output_dir else _default_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    basename = Path(video_path).stem
    # Output filename stamp. Local time is deliberate — the operator finds these
    # files by the wall-clock time they ran the command. `.astimezone()` makes
    # "local" an explicit choice rather than a naive-now accident (DTZ005), and
    # keeps the sort order stable for a single machine.
    ts_str = datetime.now(UTC).astimezone().strftime("%Y%m%dT%H%M%S")
    md_path = out_dir / f"{basename}-{ts_str}.md"
    json_path = out_dir / f"{basename}-{ts_str}.json"

    result = VideoValidationResult(
        video_path=video_path,
        status=status,
        llm_fallback=llm_fallback,
        scenes=scenes,
        model_used=model_used,
        output_path=str(md_path),
    )

    md_content = _render_markdown(result)
    md_path.write_text(md_content, encoding="utf-8")

    json_data = asdict(result)
    json_path.write_text(json.dumps(json_data, indent=2), encoding="utf-8")

    return result
