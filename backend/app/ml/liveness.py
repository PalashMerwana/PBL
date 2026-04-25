from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

CHALLENGE_TIMEOUT = 15.0
SUPPORTED_CHALLENGES = ("BLINK",)

_EAR_CLOSED_THRESHOLD = 0.19
_EAR_OPEN_THRESHOLD = 0.25
_REQUIRED_BLINKS = 2
_MAX_BLINK_FRAMES = 90


def generate_challenge() -> Dict[str, Any]:
    return {
        "challenge": "BLINK",
        "issued_at": time.time(),
        "timeout": CHALLENGE_TIMEOUT,
        "prompt": challenge_prompt("BLINK"),
    }


def challenge_prompt(challenge: str) -> str:
    return "Blink twice"


def check_liveness(
    frame: np.ndarray,
    challenge: str,
    landmarks: Dict[str, Any],
    challenge_issued_at: float,
    frames: Optional[Iterable[np.ndarray]] = None,
    is_trusted: bool = False,
) -> Dict[str, Any]:
    """Blink-only liveness: pass after two open->closed->open eye cycles."""
    if os.environ.get("NO_LIVENESS") == "1":
        return {"passed": True, "blinks": 0, "reason": "Liveness skipped (NO_LIVENESS=1)"}

    challenge = (challenge or "").upper().strip()
    if challenge != "BLINK":
        return {"passed": False, "blinks": 0, "reason": "Unsupported liveness challenge. Please blink twice."}

    try:
        elapsed = time.time() - float(challenge_issued_at)
    except (TypeError, ValueError):
        return {"passed": False, "blinks": 0, "reason": "Invalid liveness challenge timestamp."}
    if elapsed > CHALLENGE_TIMEOUT:
        return {"passed": False, "blinks": 0, "reason": "Challenge timed out."}

    sample_frames: List[np.ndarray] = []
    for sample in list(frames or [])[:_MAX_BLINK_FRAMES]:
        if sample is not None and isinstance(sample, np.ndarray) and sample.size:
            sample_frames.append(sample)
    if frame is not None and isinstance(frame, np.ndarray) and frame.size:
        sample_frames.append(frame)

    blink_result = _count_blinks(sample_frames, landmarks)
    if blink_result["blinks"] >= _REQUIRED_BLINKS:
        return {"passed": True, "blinks": blink_result["blinks"], "reason": "Blink challenge passed."}

    return {
        "passed": False,
        "blinks": blink_result["blinks"],
        "reason": f"Blink challenge failed ({blink_result['blinks']} / {_REQUIRED_BLINKS} blinks detected).",
    }


def estimate_head_pose(frame: np.ndarray, landmarks: Dict[str, Any]) -> Optional[Dict[str, float]]:
    """Compatibility shim: pose liveness is intentionally disabled."""
    return None


def _count_blinks(frames: List[np.ndarray], initial_landmarks: Dict[str, Any]) -> Dict[str, int]:
    ears: List[float] = []
    first_ear = _average_ear(initial_landmarks)
    if first_ear is not None:
        ears.append(first_ear)

    try:
        from app.ml.face_detector import detect_face
    except Exception as exc:
        logger.warning("Blink liveness could not import detector: %s", exc)
        return {"blinks": 0}

    for sample in frames:
        try:
            detection = detect_face(sample)
        except Exception as exc:
            logger.debug("Blink liveness detection failed: %s", exc)
            continue
        if not isinstance(detection, dict) or detection.get("error"):
            continue
        ear = _average_ear(detection.get("landmarks") or {})
        if ear is not None:
            ears.append(ear)

    blinks = 0
    eye_closed = False
    for ear in ears:
        if not eye_closed and ear <= _EAR_CLOSED_THRESHOLD:
            eye_closed = True
        elif eye_closed and ear >= _EAR_OPEN_THRESHOLD:
            blinks += 1
            eye_closed = False

    return {"blinks": blinks}


def _average_ear(landmarks: Dict[str, Any]) -> Optional[float]:
    if not isinstance(landmarks, dict):
        return None
    left = landmarks.get("left_eye_ear")
    right = landmarks.get("right_eye_ear")
    if left is None or right is None:
        return None
    try:
        value = (float(left) + float(right)) / 2.0
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None
    return value
