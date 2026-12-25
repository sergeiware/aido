"""LLMRoute node — Gemini File API upload + structured output + paid tier gate."""

from __future__ import annotations

import os
import sys
import time
from typing import Any

from aido.video.models import SceneSegment, VideoValidationResult
from aido.video.nodes.output_writer import write_output

_DEFAULT_MODEL = "gemini-2.5-flash"
_CHECK_ONLY_MODEL = "gemini-2.5-flash-lite"
_PROCESSING_POLL_INTERVAL = 2  # seconds
_PROCESSING_TIMEOUT = 30  # seconds

PAID_PRICING: dict[str, float] = {
    "gemini-2.5-flash-lite": 0.075,
    "gemini-2.5-flash": 0.30,
    "gemini-2.5-pro": 1.25,
}

_VIDEO_TOKENS_PER_SEC = 290  # ~258 visual + 32 audio at 1 FPS


def _get_video_duration(file_path: str) -> float:
    """Return video duration in seconds using ffprobe."""
    import subprocess

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        return float(result.stdout.strip())
    except (ValueError, subprocess.TimeoutExpired, FileNotFoundError):
        return 0.0


def _get_gemini_spend() -> float:
    """Return current-month Gemini API spend from aido spend tracking."""
    try:
        from aido.quota_platform import get_current_month_gemini_spend

        return get_current_month_gemini_spend()
    except Exception:  # noqa: BLE001 — Gemini spend fetch failure returns 0.0 (unknown spend)
        return 0.0


def _load_genai() -> Any:
    """Import and return the google-genai module. Raises ImportError if unavailable."""
    try:
        from google import genai as _genai  # google-genai >= 1.0

        return _genai
    except ImportError:
        pass
    try:
        import google.generativeai as _genai  # older google-generativeai

        return _genai
    except ImportError as exc:
        raise ImportError("google-genai is not installed. Run: pip install aido[video]") from exc


def _is_resource_exhausted(exc: Exception) -> bool:
    """Return True if exception is a Gemini quota exhaustion error (ResourceExhausted / HTTP 429)."""
    cls_name = type(exc).__name__
    if cls_name == "ResourceExhausted":
        return True
    # Some SDK versions surface as ClientError with status 429
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "quota" in msg


def paid_tier_gate(file_path: str, model: str) -> bool:
    """Display cost estimate + current spend via LangGraph interrupt.

    Returns True if user confirms. Returns False if user declines.
    """
    from langgraph.types import interrupt

    duration_sec = _get_video_duration(file_path)
    tokens = int(duration_sec * _VIDEO_TOKENS_PER_SEC)
    cost_per_1m = PAID_PRICING.get(model, 0.30)
    estimated_cost = (tokens / 1_000_000) * cost_per_1m
    spend = _get_gemini_spend()
    budget = 100.0

    message = (
        f"Paid Gemini API requested.\n"
        f"  Model:           {model}\n"
        f"  Video duration:  {duration_sec:.0f}s → ~{tokens:,} tokens\n"
        f"  Estimated cost:  ${estimated_cost:.4f}\n"
        f"  Month spend:     ${spend:.2f} / ${budget:.0f}\n"
        f"Proceed? [y/N]"
    )

    response: str = interrupt(message)
    return response.strip().lower().startswith("y")


def _upload_and_wait(client: Any, file_path: str) -> Any:
    """Upload file via Gemini File API, poll until ACTIVE."""
    uploaded = client.files.upload(file=file_path)

    deadline = time.time() + _PROCESSING_TIMEOUT
    while getattr(getattr(uploaded, "state", None), "name", None) == "PROCESSING":
        if time.time() > deadline:
            raise TimeoutError(f"Gemini File API processing timed out after {_PROCESSING_TIMEOUT}s")
        time.sleep(_PROCESSING_POLL_INTERVAL)
        uploaded = client.files.get(name=uploaded.name)

    return uploaded


def _call_generate(client: Any, model: str, uploaded: Any, prompt: str) -> Any:
    """Call generate_content with the uploaded file and prompt."""
    return client.models.generate_content(
        model=model,
        contents=[uploaded, prompt],
        config={"response_mime_type": "application/json"},
    )


def _merge_llm_into_scenes(
    scenes: list[SceneSegment], llm_scenes: list[dict[str, Any]]
) -> list[SceneSegment]:
    """Merge LLM per-scene analysis back into SceneSegment list by scene_id."""
    llm_by_id = {item["scene_id"]: item for item in llm_scenes}
    for seg in scenes:
        llm_data = llm_by_id.get(seg.scene_id)
        if llm_data:
            seg.llm_semantic_analysis = llm_data.get("llm_semantic_analysis", "")
            seg.expected_ui_present = llm_data.get("expected_ui_present")
    return scenes


def run_llm_route(
    file_path: str,
    scene_list: list[SceneSegment],
    prompt: str,
    model: str = _DEFAULT_MODEL,
    use_paid_tier: bool = False,
    check_only: bool = False,
    output_dir: str | None = None,
) -> VideoValidationResult:
    """Upload video to Gemini File API, run structured analysis, return VideoValidationResult.

    Falls back to Tier 2-only output on ResourceExhausted or when paid gate is declined.
    """
    import json as _json

    def _fallback(reason: str) -> VideoValidationResult:
        sys.stderr.write(f"[WARNING] {reason} — falling back to Tier 2 only.\n")
        return write_output(
            file_path, scene_list, "cv-only", llm_fallback=True, output_dir=output_dir
        )

    # Load genai
    try:
        genai = _load_genai()
    except ImportError:
        return _fallback("google-genai not installed")

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return _fallback("GEMINI_API_KEY not set")

    # Paid tier gate
    if use_paid_tier:
        confirmed = paid_tier_gate(file_path, model)
        if not confirmed:
            return _fallback("Paid tier declined by user")

    # Model selection
    if check_only:
        model = _CHECK_ONLY_MODEL

    # Build OCR context
    ocr_context = "\n".join(
        f"Scene {seg.scene_id} ({seg.start_time}–{seg.end_time}): {'; '.join(seg.ocr_text)}"
        for seg in scene_list
        if seg.ocr_text
    )
    full_prompt = (
        f"{prompt}\n\n"
        f"Scene timing and OCR text extracted by classical CV pipeline:\n{ocr_context}\n\n"
        f"For each scene, provide: scene_id, llm_semantic_analysis (string), expected_ui_present (bool)."
    )

    try:
        client = genai.Client(api_key=api_key)
        uploaded = _upload_and_wait(client, file_path)
        response = _call_generate(client, model, uploaded, full_prompt)

        raw = response.text or "{}"
        data = _json.loads(raw)
        llm_scenes = data.get("scenes", [])
        merged = _merge_llm_into_scenes(scene_list, llm_scenes)

        return write_output(file_path, merged, model, llm_fallback=False, output_dir=output_dir)

    except Exception as exc:  # noqa: BLE001 — LLM route failure falls back to local-only scene list
        if _is_resource_exhausted(exc):
            return _fallback("Gemini free-tier quota exhausted")
        return _fallback(f"LLM route failed ({exc})")
