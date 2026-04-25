from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent / "model_store" / "face_landmarker.task"

_LEFT_EYE = 33
_RIGHT_EYE = 263
_NOSE = 1
_MOUTH_LEFT = 61
_MOUTH_RIGHT = 291
_LEFT_EYE_EAR = (33, 160, 158, 133, 153, 144)
_RIGHT_EYE_EAR = (362, 385, 387, 263, 373, 380)

_landmarker = None
_landmarker_lock = threading.RLock()


def _get_detector():
    """Lazy-load and cache MediaPipe Tasks FaceLandmarker."""
    global _landmarker
    if _landmarker is not None:
        return _landmarker

    with _landmarker_lock:
        if _landmarker is not None:
            return _landmarker

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"MediaPipe FaceLandmarker model missing: {MODEL_PATH}")

        try:
            import mediapipe as mp

            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            _landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        except ImportError as exc:
            raise ImportError("mediapipe is required for face detection") from exc

        logger.info("MediaPipe FaceLandmarker loaded from %s", MODEL_PATH)
        return _landmarker


def warmup() -> None:
    """Public startup hook to preload the detector."""
    try:
        _get_detector()
    except Exception as exc:
        logger.warning("Face detector warmup failed: %s", exc)


def release() -> None:
    """Release the cached MediaPipe detector."""
    global _landmarker
    with _landmarker_lock:
        if _landmarker is None:
            return
        try:
            _landmarker.close()
        except Exception as exc:
            logger.debug("FaceLandmarker close failed: %s", exc)
        finally:
            _landmarker = None


def _pixel(face_landmarks: Any, index: int, width: int, height: int) -> Tuple[int, int]:
    lm = face_landmarks[index]
    x = int(round(float(lm.x) * width))
    y = int(round(float(lm.y) * height))
    return max(0, min(width - 1, x)), max(0, min(height - 1, y))


def _eye_aspect_ratio(face_landmarks: Any, indices: Tuple[int, int, int, int, int, int], width: int, height: int) -> float:
    try:
        points = [np.asarray(_pixel(face_landmarks, index, width, height), dtype=np.float32) for index in indices]
        vertical_1 = float(np.linalg.norm(points[1] - points[5]))
        vertical_2 = float(np.linalg.norm(points[2] - points[4]))
        horizontal = float(np.linalg.norm(points[0] - points[3]))
        if horizontal <= 1e-6:
            return 0.0
        return (vertical_1 + vertical_2) / (2.0 * horizontal)
    except Exception:
        return 0.0


def detect_face(frame: np.ndarray) -> Optional[Dict[str, Any]]:
    """
    Detect one face using MediaPipe Tasks FaceLandmarker.

    Input is an OpenCV BGR frame. Detection runs on RGB. The returned crop is
    160x160 RGB and landmarks include exactly the five reference keypoints.
    """
    if frame is None or not isinstance(frame, np.ndarray):
        return None
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        return None

    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return None

    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except cv2.error as exc:
        logger.warning("Invalid image for face detection: %s", exc)
        return None

    try:
        import mediapipe as mp

        detector = _get_detector()
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with _landmarker_lock:
            result = detector.detect(mp_image)
    except FileNotFoundError as exc:
        logger.error("Face detector model missing: %s", exc)
        return {"error": "missing_model", "detail": str(exc)}
    except Exception as exc:
        logger.error("Face detection failed: %s", exc)
        return None

    if not getattr(result, "face_landmarks", None):
        return None

    face_landmarks = result.face_landmarks[0]
    xs = [float(lm.x) * width for lm in face_landmarks]
    ys = [float(lm.y) * height for lm in face_landmarks]
    if not xs or not ys:
        return None

    x1 = max(0, int(np.floor(min(xs))))
    y1 = max(0, int(np.floor(min(ys))))
    x2 = min(width, int(np.ceil(max(xs))))
    y2 = min(height, int(np.ceil(max(ys))))
    if x2 <= x1 or y2 <= y1:
        return None

    face_region = rgb[y1:y2, x1:x2]
    if face_region.size == 0:
        return None

    try:
        face_crop = cv2.resize(face_region, (160, 160), interpolation=cv2.INTER_AREA)
    except cv2.error as exc:
        logger.warning("Face crop resize failed: %s", exc)
        return None

    landmarks = {
        "left_eye": _pixel(face_landmarks, _LEFT_EYE, width, height),
        "right_eye": _pixel(face_landmarks, _RIGHT_EYE, width, height),
        "nose": _pixel(face_landmarks, _NOSE, width, height),
        "mouth_left": _pixel(face_landmarks, _MOUTH_LEFT, width, height),
        "mouth_right": _pixel(face_landmarks, _MOUTH_RIGHT, width, height),
        "left_eye_ear": _eye_aspect_ratio(face_landmarks, _LEFT_EYE_EAR, width, height),
        "right_eye_ear": _eye_aspect_ratio(face_landmarks, _RIGHT_EYE_EAR, width, height),
    }

    return {
        "face_crop": face_crop.astype(np.uint8, copy=False),
        "confidence": 1.0,
        "landmarks": landmarks,
        "bbox": [x1, y1, x2, y2],
    }
