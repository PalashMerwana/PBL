from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_model = None
_transform = None
_model_lock = threading.RLock()


def _get_model():
    """Lazy-load FaceNet InceptionResnetV1(vggface2) on CPU as a cached singleton."""
    global _model, _transform
    if _model is not None and _transform is not None:
        return _model, _transform

    with _model_lock:
        if _model is not None and _transform is not None:
            return _model, _transform

        cache_dir = Path(__file__).parent / "model_store" / "torch_cache"
        os.environ.setdefault("TORCH_HOME", str(cache_dir))

        try:
            from facenet_pytorch import InceptionResnetV1
            from torchvision import transforms
        except ImportError as exc:
            raise ImportError("facenet-pytorch, torch, and torchvision are required for embeddings") from exc

        _model = InceptionResnetV1(pretrained="vggface2").eval().to("cpu")
        _transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        logger.info("FaceNet InceptionResnetV1(vggface2) loaded on CPU")
        return _model, _transform


def warmup() -> None:
    """Public startup hook to preload the FaceNet embedder."""
    try:
        _get_model()
    except Exception as exc:
        logger.warning("FaceNet warmup failed: %s", exc)


def generate_embedding(face_crop: np.ndarray) -> Optional[np.ndarray]:
    """Return a 512-D L2-normalized FaceNet embedding for a 160x160 RGB crop."""
    if face_crop is None or not isinstance(face_crop, np.ndarray):
        return None
    if face_crop.ndim != 3 or face_crop.shape[2] != 3 or face_crop.size == 0:
        return None

    if face_crop.shape[:2] != (160, 160):
        try:
            import cv2

            face_crop = cv2.resize(face_crop, (160, 160), interpolation=cv2.INTER_AREA)
        except Exception as exc:
            logger.warning("Embedding resize failed: %s", exc)
            return None

    if face_crop.dtype != np.uint8:
        face_crop = np.clip(face_crop, 0, 255).astype(np.uint8)

    try:
        import torch
        from PIL import Image

        model, transform = _get_model()
        tensor = transform(Image.fromarray(face_crop)).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            embedding = model(tensor).detach().cpu().numpy().reshape(-1).astype(np.float32)
    except Exception as exc:
        logger.error("FaceNet embedding inference failed: %s", exc)
        return None

    if embedding.shape != (512,):
        logger.error("Unexpected embedding shape: %s", embedding.shape)
        return None

    norm = float(np.linalg.norm(embedding))
    if not np.isfinite(norm) or norm <= 1e-8:
        return None
    return (embedding / norm).astype(np.float32)


def embeddings_to_list(embedding: np.ndarray) -> list:
    if embedding is None:
        return []
    return np.asarray(embedding, dtype=np.float32).reshape(-1).tolist()


def list_to_embedding(data: list) -> np.ndarray:
    return np.asarray(data, dtype=np.float32).reshape(-1)
