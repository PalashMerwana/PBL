from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CHALLENGE_TIMEOUT = 15.0
SUPPORTED_CHALLENGES = ("LEFT", "RIGHT")
_LEFT_YAW_THRESHOLD = 20.0
_RIGHT_YAW_THRESHOLD = -20.0

_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),       # nose
        (-35.0, -35.0, -35.0), # left eye
        (35.0, -35.0, -35.0),  # right eye
        (-30.0, 35.0, -35.0),  # mouth left
        (30.0, 35.0, -35.0),   # mouth right
        (0.0, 75.0, -45.0),    # approximate chin
    ],
    dtype=np.float64,
)


def generate_challenge() -> Dict[str, Any]:
    challenge = random.choice(SUPPORTED_CHALLENGES)
    return {
        "challenge": challenge,
        "issued_at": time.time(),
        "timeout": CHALLENGE_TIMEOUT,
        "prompt": challenge_prompt(challenge),
    }


def challenge_prompt(challenge: str) -> str:
    labels = {"LEFT": "Turn your head left", "RIGHT": "Turn your head right"}
    return labels.get((challenge or "").upper(), "Turn your head")


def check_liveness(
    frame: np.ndarray,
    challenge: str,
    landmarks: Dict[str, Any],
    challenge_issued_at: float,
    frames: Any = None,
    is_trusted: bool = False,
) -> Dict[str, Any]:
    """Active LEFT/RIGHT challenge-response using solvePnP yaw."""
    if os.environ.get("NO_LIVENESS") == "1":
        return {"passed": True, "yaw": 0.0, "reason": "Liveness skipped (NO_LIVENESS=1)"}

    challenge = (challenge or "").upper().strip()
    if challenge not in SUPPORTED_CHALLENGES:
        return {"passed": False, "yaw": 0.0, "reason": f"Unsupported liveness challenge: {challenge}"}

    try:
        elapsed = time.time() - float(challenge_issued_at)
    except (TypeError, ValueError):
        return {"passed": False, "yaw": 0.0, "reason": "Invalid liveness challenge timestamp."}
    if elapsed > CHALLENGE_TIMEOUT:
        return {"passed": False, "yaw": 0.0, "reason": "Challenge timed out."}

    pose = estimate_head_pose(frame, landmarks)
    if pose is None:
        return {"passed": False, "yaw": 0.0, "reason": "Could not estimate head pose."}

    yaw = float(pose["yaw"])
    passed = (challenge == "LEFT" and yaw > _LEFT_YAW_THRESHOLD) or (
        challenge == "RIGHT" and yaw < _RIGHT_YAW_THRESHOLD
    )
    if not passed:
        expected = "yaw > +20 deg" if challenge == "LEFT" else "yaw < -20 deg"
        return {"passed": False, "yaw": round(yaw, 2), "reason": f"Expected {challenge} head turn ({expected}); yaw={yaw:.1f} deg."}

    return {"passed": True, "yaw": round(yaw, 2), "reason": "Liveness challenge passed."}


def estimate_head_pose(frame: np.ndarray, landmarks: Dict[str, Any]) -> Optional[Dict[str, float]]:
    if frame is None or not isinstance(frame, np.ndarray) or frame.ndim < 2:
        return None
    if not isinstance(landmarks, dict):
        return None

    try:
        nose = np.asarray(landmarks["nose"], dtype=np.float64)
        left_eye = np.asarray(landmarks["left_eye"], dtype=np.float64)
        right_eye = np.asarray(landmarks["right_eye"], dtype=np.float64)
        mouth_left = np.asarray(landmarks["mouth_left"], dtype=np.float64)
        mouth_right = np.asarray(landmarks["mouth_right"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None

    mouth_mid = (mouth_left + mouth_right) / 2.0
    eye_mid = (left_eye + right_eye) / 2.0
    chin = np.asarray(landmarks.get("chin", [nose[0], mouth_mid[1] + np.linalg.norm(mouth_mid - eye_mid)]), dtype=np.float64)

    image_points = np.array([nose, left_eye, right_eye, mouth_left, mouth_right, chin], dtype=np.float64)
    if image_points.shape != (6, 2) or not np.isfinite(image_points).all():
        return None

    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return None

    focal_length = float(width)
    camera_matrix = np.array(
        [[focal_length, 0.0, width / 2.0], [0.0, focal_length, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        ok, rotation_vector, _translation_vector = cv2.solvePnP(
            _MODEL_POINTS_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        projection = np.hstack((rotation_matrix, np.zeros((3, 1), dtype=np.float64)))
        _angles, _mtx_r, _mtx_q, _qx, _qy, _qz = cv2.RQDecomp3x3(projection[:, :3])
    except cv2.error as exc:
        logger.debug("solvePnP yaw estimation failed: %s", exc)
        return None

    # OpenCV returns angles as (pitch/x, yaw/y, roll/z) in degrees.
    return {"pitch": float(_angles[0]), "yaw": float(_angles[1]), "roll": float(_angles[2])}
