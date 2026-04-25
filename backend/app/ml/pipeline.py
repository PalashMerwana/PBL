from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from app.ml.embedder import embeddings_to_list, generate_embedding
from app.ml.face_detector import detect_face
from app.ml.liveness import check_liveness
from app.ml.recognizer import DISTANCE_THRESHOLD, recognize_user

logger = logging.getLogger(__name__)


def authenticate_user(
    frame: np.ndarray,
    challenge: str,
    challenge_issued_at: float,
    prototype_embeddings: Dict[str, List[np.ndarray]],
    liveness_frames: Optional[List[np.ndarray]] = None,
) -> Dict[str, Any]:
    """End-to-end facial authentication matching the reference pipeline."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return _denied("Invalid image.", liveness=False)

    try:
        detection = detect_face(frame)
    except Exception as exc:
        logger.error("Face detection raised: %s", exc)
        return _denied("Face detection failed.", liveness=False)

    if detection is None:
        return _denied("no_face", liveness=False)
    if not isinstance(detection, dict):
        return _denied("Invalid face detection output.", liveness=False)
    if detection.get("error") == "missing_model":
        return _denied("Face detection model file is missing.", liveness=False)
    if detection.get("error"):
        return _denied(str(detection.get("detail") or detection.get("error")), liveness=False)

    face_crop = detection.get("face_crop")
    landmarks = detection.get("landmarks")
    if face_crop is None or not isinstance(landmarks, dict):
        return _denied("Invalid face detection output.", liveness=False)

    if os.environ.get("NO_LIVENESS") == "1":
        liveness_result = {"passed": True, "reason": "Liveness skipped (NO_LIVENESS=1)"}
    else:
        try:
            liveness_result = check_liveness(frame, challenge, landmarks, challenge_issued_at, frames=liveness_frames)
        except Exception as exc:
            logger.error("Liveness check raised: %s", exc)
            return _denied("Liveness check failed.", liveness=False)

    if not isinstance(liveness_result, dict) or not liveness_result.get("passed"):
        reason = "Liveness check failed."
        if isinstance(liveness_result, dict):
            reason = str(liveness_result.get("reason") or reason)
        return _denied(reason, liveness=False)

    try:
        embedding = generate_embedding(face_crop)
    except Exception as exc:
        logger.error("Embedding generation raised: %s", exc)
        return _denied("Could not generate face embedding.", liveness=True)

    if embedding is None:
        return _denied("Could not generate face embedding.", liveness=True)

    if not prototype_embeddings:
        return _denied("No enrolled face prototypes available.", liveness=True)

    try:
        recognition = recognize_user(embedding, prototype_embeddings)
    except Exception as exc:
        logger.error("Recognition raised: %s", exc)
        return _denied("Face recognition failed.", liveness=True)

    user = str(recognition.get("user") or "unknown")
    confidence = _float_value(recognition.get("confidence"), 0.0)
    distance = _float_value(recognition.get("distance"), 9.9)
    method = str(recognition.get("method") or "euclidean")

    if user == "unknown" or distance > DISTANCE_THRESHOLD:
        return {
            "status": "denied",
            "user": "unknown",
            "liveness": True,
            "confidence": 0.0,
            "detail": f"Face not recognised (distance={distance:.3f}, method={method}).",
        }

    return {
        "status": "granted",
        "user": user,
        "liveness": True,
        "confidence": round(confidence, 4),
        "detail": f"Access granted (distance={distance:.3f}, method={method}).",
    }


def decode_frame(image_bytes: bytes) -> Optional[np.ndarray]:
    """Decode JPEG/PNG bytes into an OpenCV BGR image."""
    if not image_bytes:
        return None
    try:
        data = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning("Could not decode image: %s", exc)
        return None
    if frame is None or frame.size == 0:
        return None
    return frame


def enroll_user(frames: List[np.ndarray], username: str) -> Dict[str, Any]:
    """Create FaceNet prototype embeddings from enrollment frames."""
    if not frames:
        return {
            "ok": False,
            "username": username,
            "embeddings": [],
            "count": 0,
            "message": "No frames provided for enrollment.",
        }

    embeddings: List[np.ndarray] = []
    for frame in frames:
        if frame is None or not isinstance(frame, np.ndarray):
            continue
        try:
            detection = detect_face(frame)
        except Exception as exc:
            logger.debug("Enrollment detection failed: %s", exc)
            continue
        if not isinstance(detection, dict) or detection.get("error"):
            continue

        embedding = generate_embedding(detection.get("face_crop"))
        if embedding is not None:
            embeddings.append(embedding)

    if not embeddings:
        return {
            "ok": False,
            "username": username,
            "embeddings": [],
            "count": 0,
            "message": f"No valid faces found in any of {len(frames)} frames.",
        }

    return {
        "ok": True,
        "username": username,
        "embeddings": [embeddings_to_list(embedding) for embedding in embeddings],
        "count": len(embeddings),
        "message": f"Enrolled {len(embeddings)} embeddings.",
    }


def _denied(detail: str, liveness: bool) -> Dict[str, Any]:
    return {
        "status": "denied",
        "user": "unknown",
        "liveness": bool(liveness),
        "confidence": 0.0,
        "detail": detail,
    }


def _float_value(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)
