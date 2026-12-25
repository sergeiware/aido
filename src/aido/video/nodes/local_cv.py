"""LocalCV node — scene detection + keyframe extraction + dHash dedup."""

from __future__ import annotations

import itertools
import subprocess
import tempfile
from pathlib import Path

from aido.video.models import SceneSegment

_DHASH_THRESHOLD = 5  # Hamming distance below which frames are considered duplicates


def _dhash(image_path: str, hash_size: int = 8) -> int:
    """Compute dHash perceptual hash as an integer for the image at image_path."""
    try:
        import cv2  # lazy import — only available with [video] extra
    except ImportError:
        return 0

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    resized = cv2.resize(img, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    # Pack bits into integer
    result = 0
    for row in diff:
        for bit in row:
            result = (result << 1) | int(bit)
    return result


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _seconds_to_timecode(seconds: float) -> str:
    """Convert float seconds to MM:SS.mmm string."""
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:06.3f}"


def _extract_keyframe(video_path: str, midpoint: float, output_path: str) -> bool:
    """Extract a single frame at `midpoint` seconds from `video_path` to `output_path`.

    Uses OpenCV (a required dependency of the video feature) rather than the ffmpeg
    CLI, so keyframe extraction does not silently degrade when the ffmpeg binary is
    absent from PATH. Returns True only if a frame was decoded and written.
    """
    try:
        import cv2  # lazy import — only available with [video] extra
    except ImportError:
        return False

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, midpoint * 1000.0)
        ok, frame = cap.read()
        if (not ok or frame is None) and (fps := cap.get(cv2.CAP_PROP_FPS)) > 0:
            # Some containers don't support millisecond seeking — fall back to frame index.
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(midpoint * fps))
            ok, frame = cap.read()
        if not ok or frame is None:
            return False
        return bool(cv2.imwrite(output_path, frame))
    finally:
        cap.release()


def _video_duration_seconds(video_path: str) -> float:
    """Return video duration in seconds via OpenCV (frame_count / fps); 0.0 if unknown."""
    try:
        import cv2  # lazy import — only available with [video] extra
    except ImportError:
        return 0.0

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and fps > 0 and frame_count and frame_count > 0:
            return frame_count / fps
        return 0.0
    finally:
        cap.release()


def _timecode_seconds(tc: object) -> float:
    get_seconds = getattr(tc, "get_seconds", None)
    if callable(get_seconds):
        return float(get_seconds())
    return float(tc.seconds)  # type: ignore[attr-defined]


def _detect_scenes_pyscenedetect(video_path: str, threshold: float) -> list[tuple[float, float]]:
    """Return list of (start_sec, end_sec) tuples using PySceneDetect AdaptiveDetector."""
    try:
        from scenedetect import SceneManager, open_video  # type: ignore[import-untyped]
        from scenedetect.detectors import AdaptiveDetector  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "PySceneDetect is required for video scene detection but is not installed. "
            "Install the video extra: `pip install -e '.[video]'` (or run `aido doctor --fix`)."
        ) from exc

    video = open_video(video_path)
    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=threshold))
    scene_manager.detect_scenes(video)

    scene_list = scene_manager.get_scene_list()
    if not scene_list:
        # Treat entire video as a single scene
        duration = _timecode_seconds(video.duration) if video.duration else 0.0
        return [(0.0, duration)]

    return [(_timecode_seconds(s), _timecode_seconds(e)) for s, e in scene_list]


def _detect_scenes_ffmpeg(video_path: str, threshold: float) -> list[tuple[float, float]]:
    """Return list of (start_sec, end_sec) tuples using ffmpeg scdet filter.

    This detector is explicitly ffmpeg-backed; the ffmpeg binary is required. Total
    duration is probed via OpenCV (no ffprobe dependency). If the ffmpeg binary is
    absent, raise a clear RuntimeError rather than returning an empty/degraded result.
    """
    total_duration = _video_duration_seconds(video_path)

    scdet_cmd = [
        "ffmpeg",
        "-i",
        video_path,
        "-vf",
        f"select='gt(scene,{threshold / 100:.2f})',showinfo",
        "-vsync",
        "vfr",
        "-f",
        "null",
        "-",
    ]
    try:
        scdet_result = subprocess.run(
            scdet_cmd, capture_output=True, text=True, timeout=120, check=False
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "The ffmpeg binary is required for scene_detector='ffmpeg' but was not found "
            "on PATH. Install ffmpeg (e.g. `apt install ffmpeg`) or use the default "
            "scene_detector='pyscenedetect', which is OpenCV-backed and needs no ffmpeg CLI."
        ) from exc

    import re

    timestamps = [0.0]
    for line in scdet_result.stderr.splitlines():
        m = re.search(r"pts_time:([\d.]+)", line)
        if m:
            t = float(m.group(1))
            if t > timestamps[-1] + 0.1:
                timestamps.append(t)

    if total_duration > 0:
        timestamps.append(total_duration)
    elif len(timestamps) == 1:
        timestamps.append(0.0)

    return list(itertools.pairwise(timestamps))


def run_local_cv(
    video_path: str,
    scene_detector: str = "pyscenedetect",
    threshold: float = 3.0,
    tmpdir: str | None = None,
) -> list[SceneSegment]:
    """Run scene detection + keyframe extraction on `video_path`.

    Returns a list of SceneSegment with start_time, end_time, and keyframe_path populated.
    Frames with Hamming distance < _DHASH_THRESHOLD within a scene are deduplicated.
    """
    if scene_detector == "transnetv2":
        raise NotImplementedError(
            "TransNetV2 not yet implemented — use --scene-detector pyscenedetect"
        )

    if scene_detector == "ffmpeg":
        raw_scenes = _detect_scenes_ffmpeg(video_path, threshold)
    else:
        raw_scenes = _detect_scenes_pyscenedetect(video_path, threshold)

    work_dir = tmpdir or tempfile.mkdtemp(prefix="aido_video_")
    segments: list[SceneSegment] = []
    seen_hashes: list[int] = []

    for idx, (start_sec, end_sec) in enumerate(raw_scenes):
        midpoint = (start_sec + end_sec) / 2.0
        keyframe_path = str(Path(work_dir) / f"scene_{idx:04d}.jpg")
        extracted = _extract_keyframe(video_path, midpoint, keyframe_path)

        if not extracted:
            keyframe_path = ""

        # dHash dedup: skip this frame if too similar to a previously seen one
        if extracted and keyframe_path:
            h = _dhash(keyframe_path)
            is_dup = any(_hamming_distance(h, prev) < _DHASH_THRESHOLD for prev in seen_hashes)
            if is_dup:
                # Still record the scene segment but share previous keyframe
                keyframe_path = segments[-1].keyframe_path if segments else keyframe_path
            else:
                seen_hashes.append(h)

        segments.append(
            SceneSegment(
                scene_id=idx,
                start_time=_seconds_to_timecode(start_sec),
                end_time=_seconds_to_timecode(end_sec),
                keyframe_path=keyframe_path,
            )
        )

    return segments
