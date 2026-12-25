"""LocalOCR node — platform-dispatched OCR with OpenCV preprocessing."""

from __future__ import annotations

import platform

from aido.video.models import SceneSegment


def _preprocess_frame(image_path: str) -> str:
    """Apply grayscale + sharpen kernel. Returns path to preprocessed image (same file, in-place)."""
    import cv2  # lazy import
    import numpy as np

    img = cv2.imread(image_path)
    if img is None:
        return image_path
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(gray, -1, kernel)
    cv2.imwrite(image_path, sharpened)
    return image_path


def _ocr_apple_vision(image_path: str) -> list[str]:
    """OCR using macOS Apple Vision framework via pyobjc."""
    import Vision  # type: ignore[import-not-found]
    from Foundation import NSURL  # type: ignore[import-not-found]

    url = NSURL.fileURLWithPath_(image_path)
    request_handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request_handler.performRequests_error_([request], None)

    results = []
    for observation in request.results() or []:
        candidate = observation.topCandidates_(1)
        if candidate:
            results.append(str(candidate[0].string()))
    return results


def _ocr_rapidocr(image_path: str) -> list[str]:
    """OCR using RapidOCR (ONNX)."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "RapidOCR (rapidocr_onnxruntime) is required for OCR but is not installed. "
            "Install the video extra: `pip install -e '.[video]'` (or run `aido doctor --fix`)."
        ) from exc

    ocr = RapidOCR()
    result, _ = ocr(image_path)
    if not result:
        return []
    return [item[1] for item in result if item and len(item) > 1]


def _ocr_easyocr(image_path: str) -> list[str]:
    """OCR using EasyOCR."""
    import easyocr  # type: ignore[import-untyped]

    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(image_path)
    return [text for (_, text, _) in results]


def _ocr_tesseract(image_path: str) -> list[str]:
    """OCR using Tesseract via pytesseract."""
    import pytesseract  # type: ignore[import-untyped]

    text = pytesseract.image_to_string(image_path)
    return [line for line in text.splitlines() if line.strip()]


_KNOWN_ENGINES = ("apple-vision", "rapidocr", "easyocr", "tesseract")


def _dispatch_ocr(engine: str, image_path: str) -> list[str]:
    """Dispatch to the named OCR backend. Resolved after module load — patchable by tests."""
    if engine == "apple-vision":
        return _ocr_apple_vision(image_path)
    if engine == "rapidocr":
        return _ocr_rapidocr(image_path)
    if engine == "easyocr":
        return _ocr_easyocr(image_path)
    if engine == "tesseract":
        return _ocr_tesseract(image_path)
    raise ValueError(f"Unknown OCR engine: {engine!r}. Choose from: {list(_KNOWN_ENGINES)}")


def run_local_ocr(
    scene_list: list[SceneSegment],
    ocr_engine: str = "auto",
    preprocess: bool = True,
) -> list[SceneSegment]:
    """Enrich each SceneSegment with ocr_text extracted from its keyframe.

    `ocr_engine` is resolved from "auto" using platform detection before calling.
    The `validate_video_config()` gate ensures the resolved engine is valid for the platform.
    """
    if ocr_engine == "auto":
        ocr_engine = "apple-vision" if platform.system() == "Darwin" else "rapidocr"

    if ocr_engine not in _KNOWN_ENGINES:
        raise ValueError(f"Unknown OCR engine: {ocr_engine!r}. Choose from: {list(_KNOWN_ENGINES)}")

    for segment in scene_list:
        if not segment.keyframe_path:
            continue
        frame_path = segment.keyframe_path
        if preprocess:
            frame_path = _preprocess_frame(frame_path)
        try:
            segment.ocr_text = _dispatch_ocr(ocr_engine, frame_path)
        except ValueError:
            raise
        except Exception:  # noqa: BLE001 — OCR failure for one frame leaves ocr_text empty; scene list continues
            segment.ocr_text = []

    return scene_list
