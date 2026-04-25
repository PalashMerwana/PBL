from __future__ import annotations

import json
import logging
import pickle
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parent / "model_store"
SVM_PATH = MODEL_DIR / "svm_classifier.pkl"
LABELS_PATH = MODEL_DIR / "label_map.json"

DISTANCE_THRESHOLD = 0.9
SVM_PROB_THRESHOLD = 0.55
AMBIGUITY_MARGIN = 0.05
MIN_EUCLIDEAN_CONFIDENCE = 0.10

_model_lock = threading.RLock()
_svm_model: Optional[object] = None
_label_map: Optional[Dict[int, str]] = None


def recognize_user(embedding: np.ndarray, prototype_embeddings: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
    """Recognize via Euclidean nearest prototype distance, with optional SVM confidence."""
    query = _normalize_embedding(embedding)
    if query is None:
        return _unknown(9.9, "invalid_embedding")
    if not prototype_embeddings:
        return _unknown(9.9, "no_prototypes")

    best_user, best_distance, second_user, second_distance = _nearest_prototype(query, prototype_embeddings)
    if best_user == "unknown" or not np.isfinite(best_distance):
        return _unknown(9.9, "no_prototypes")
    if best_distance > DISTANCE_THRESHOLD:
        return _unknown(best_distance, "euclidean")
    if second_user != "unknown" and (second_distance - best_distance) < AMBIGUITY_MARGIN:
        return _unknown(best_distance, "ambiguity")

    with _model_lock:
        svm, label_map = _load_classifier_locked()
        if svm is not None and label_map:
            try:
                svm_user, svm_confidence = _svm_predict(query, svm, label_map)
                if svm_user == best_user and svm_confidence >= SVM_PROB_THRESHOLD:
                    return {
                        "user": best_user,
                        "confidence": round(float(svm_confidence), 4),
                        "distance": float(best_distance),
                        "method": "svm",
                    }
            except Exception as exc:
                logger.warning("SVM prediction failed; using Euclidean confidence: %s", exc)

    confidence = _distance_confidence(best_distance)
    if confidence < MIN_EUCLIDEAN_CONFIDENCE:
        return _unknown(best_distance, "low_confidence")
    return {
        "user": best_user,
        "confidence": round(confidence, 4),
        "distance": float(best_distance),
        "method": "euclidean",
    }


def train_classifier(prototype_embeddings: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
    """Train optional probability SVM from existing normalized prototypes."""
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import LabelEncoder, Normalizer
        from sklearn.svm import SVC
    except ImportError:
        return {"ok": False, "message": "scikit-learn not installed"}

    X: List[np.ndarray] = []
    names: List[str] = []
    for name, embeddings in (prototype_embeddings or {}).items():
        for embedding in embeddings or []:
            normalized = _normalize_embedding(embedding)
            if normalized is not None:
                X.append(normalized)
                names.append(str(name))

    unique_names = sorted(set(names))
    if len(X) < 2 or len(unique_names) < 2:
        _clear_classifier_artifacts()
        return {"ok": False, "classes": len(unique_names), "samples": len(X), "message": "Need at least 2 samples across 2 users."}

    try:
        encoder = LabelEncoder()
        y = encoder.fit_transform(names)
        model = Pipeline([("norm", Normalizer()), ("svm", SVC(kernel="linear", probability=True))])
        model.fit(np.stack(X, axis=0).astype(np.float32), y)
        label_map = {int(i): str(name) for i, name in enumerate(encoder.classes_)}

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        with open(SVM_PATH, "wb") as handle:
            pickle.dump(model, handle)
        with open(LABELS_PATH, "w", encoding="utf-8") as handle:
            json.dump(label_map, handle, indent=2)

        global _svm_model, _label_map
        with _model_lock:
            _svm_model = model
            _label_map = label_map

        return {"ok": True, "classes": len(label_map), "samples": len(X)}
    except Exception as exc:
        logger.error("SVM training failed: %s", exc)
        return {"ok": False, "message": f"Training error: {exc}"}


def _normalize_embedding(embedding: Any) -> Optional[np.ndarray]:
    try:
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    except Exception:
        return None
    if vector.shape != (512,):
        return None
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-8:
        return None
    return (vector / norm).astype(np.float32)


def _nearest_prototype(query: np.ndarray, prototypes: Dict[str, List[np.ndarray]]) -> Tuple[str, float, str, float]:
    user_distances: Dict[str, float] = {}
    for name, embeddings in (prototypes or {}).items():
        user_name = str(name)
        for embedding in embeddings or []:
            prototype = _normalize_embedding(embedding)
            if prototype is None:
                continue
            distance = float(np.linalg.norm(query - prototype))
            current = user_distances.get(user_name, float("inf"))
            if distance < current:
                user_distances[user_name] = distance

    best_user = "unknown"
    best_distance = float("inf")
    second_user = "unknown"
    second_distance = float("inf")
    for user_name, distance in user_distances.items():
        if distance < best_distance:
            second_user, second_distance = best_user, best_distance
            best_user, best_distance = user_name, distance
        elif distance < second_distance:
            second_user, second_distance = user_name, distance
    return best_user, best_distance, second_user, second_distance


def _distance_confidence(distance: float) -> float:
    return max(0.0, min(1.0, 1.0 - (float(distance) / DISTANCE_THRESHOLD)))


def _svm_predict(embedding: np.ndarray, svm: object, label_map: Dict[int, str]) -> Tuple[str, float]:
    probs = svm.predict_proba(embedding.reshape(1, -1))[0]
    index = int(np.argmax(probs))
    return str(label_map.get(index, "unknown")), float(probs[index])


def _load_classifier_locked() -> Tuple[Optional[object], Optional[Dict[int, str]]]:
    global _svm_model, _label_map
    if _svm_model is not None and _label_map is not None:
        return _svm_model, _label_map
    if not (SVM_PATH.exists() and LABELS_PATH.exists()):
        return None, None
    try:
        with open(SVM_PATH, "rb") as handle:
            _svm_model = pickle.load(handle)
        with open(LABELS_PATH, "r", encoding="utf-8") as handle:
            _label_map = {int(k): str(v) for k, v in json.load(handle).items()}
    except Exception as exc:
        logger.warning("Could not load SVM classifier: %s", exc)
        _clear_classifier_artifacts()
    return _svm_model, _label_map


def _clear_classifier_artifacts() -> None:
    global _svm_model, _label_map
    with _model_lock:
        _svm_model = None
        _label_map = None
    for path in (SVM_PATH, LABELS_PATH):
        try:
            path.unlink(missing_ok=True)
        except Exception:
            logger.debug("Could not remove classifier artifact: %s", path)


def _unknown(distance: float, method: str) -> Dict[str, Any]:
    return {"user": "unknown", "confidence": 0.0, "distance": float(distance), "method": method}
