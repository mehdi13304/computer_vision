"""Backend YOLO26n (classification + segmentation) issu du dossier `computer vision/`.

Produit les mêmes sorties que les backends PatchCore et YOLO11n :
- image_label   : int (1 = défectueuse, 0 = saine)
- image_score   : float entre 0 et 1 (max(1 - P(good), max_seg_conf))
- defect_type   : "broken_large" | "broken_small" | "contamination" | "good"
- mask_image    : ndarray uint8 (H, W, 3) binaire {0, 255}
- overlay_image : ndarray BGR uint8 (H, W, 3) avec masque rouge superposé
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CV_DIR = PROJECT_ROOT / "computer vision"

DEFAULT_CLS_WEIGHTS = CV_DIR / "runs" / "classify" / "bottle_yolo26n" / "weights" / "best.pt"
DEFAULT_SEG_WEIGHTS = CV_DIR / "runs" / "segment" / "bottle_yolo26n_seg" / "weights" / "best.pt"
DEFAULT_SEG_CONF = 0.25

OVERLAY_COLOR_BGR = np.array([0, 0, 255], dtype=np.float32)

_MODEL_CACHE: dict[tuple[str, float], object] = {}


def _resolve_weights_paths(
    cls_weights: str | Path | None = None,
    seg_weights: str | Path | None = None,
) -> tuple[Path, Path]:
    cls_path = Path(cls_weights or os.getenv("YOLO26_CLS_WEIGHTS", str(DEFAULT_CLS_WEIGHTS)))
    seg_path = Path(seg_weights or os.getenv("YOLO26_SEG_WEIGHTS", str(DEFAULT_SEG_WEIGHTS)))
    return cls_path, seg_path


def get_yolo26_status(
    cls_weights: str | Path | None = None,
    seg_weights: str | Path | None = None,
) -> dict[str, object]:
    """Retourne l'état de disponibilité du backend YOLO26n (sans charger les modèles)."""
    cls_path, seg_path = _resolve_weights_paths(cls_weights, seg_weights)
    ultralytics_installed = importlib.util.find_spec("ultralytics") is not None
    return {
        "available": bool(ultralytics_installed and cls_path.is_file()),
        "ultralytics_installed": ultralytics_installed,
        "cls_weights": str(cls_path),
        "cls_weights_exists": cls_path.is_file(),
        "seg_weights": str(seg_path),
        "seg_weights_exists": seg_path.is_file(),
    }


def _load_yolo_model(weights_path: Path, stage_label: str):
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Poids YOLO26n ({stage_label}) introuvables : {weights_path}."
        )

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as error:
        if error.name == "ultralytics":
            raise ImportError(
                "Le paquet 'ultralytics' n'est pas installé dans cet environnement Python. "
                "Installez-le avec : pip install ultralytics>=8.3.0"
            ) from error
        raise

    resolved = str(weights_path.resolve())
    mtime = weights_path.stat().st_mtime
    cache_key = (resolved, mtime)
    if cache_key not in _MODEL_CACHE:
        _MODEL_CACHE[cache_key] = YOLO(resolved)
    return _MODEL_CACHE[cache_key]


def _decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("fichier invalide : une image est attendue")
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("fichier invalide : une image est attendue")
    return image


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def run_yolo26_pipeline(
    image_bytes: bytes,
    cls_weights: str | Path | None = None,
    seg_weights: str | Path | None = None,
    seg_conf: float | None = None,
    cls_model=None,
    seg_model=None,
) -> tuple[int, float, str, np.ndarray, np.ndarray]:
    """Exécute YOLO26n (cls + seg) et retourne (label, score, defect_type, mask_bgr, overlay_bgr)."""
    image = _decode_image_bytes(image_bytes)
    h, w = image.shape[:2]

    cls_path, seg_path = _resolve_weights_paths(cls_weights, seg_weights)
    seg_conf = (
        float(os.getenv("YOLO26_SEG_CONF", DEFAULT_SEG_CONF))
        if seg_conf is None
        else seg_conf
    )

    if cls_model is None:
        cls_model = _load_yolo_model(cls_path, stage_label="classify")
    if seg_model is None and seg_path.is_file():
        seg_model = _load_yolo_model(seg_path, stage_label="segment")

    # 1. Classification YOLO26n-cls (good, broken_large, broken_small, contamination)
    cls_res = cls_model.predict(source=image, verbose=False)[0]
    probs = cls_res.probs
    top_idx = int(probs.top1)
    pred_class = str(cls_res.names[top_idx])
    probs_list = _to_numpy(probs.data).astype(np.float32).tolist()
    probs_map = {str(cls_res.names[i]): float(p) for i, p in enumerate(probs_list)}

    is_defective = pred_class != "good"
    cls_anomaly = float(np.clip(1.0 - probs_map.get("good", 0.0), 0.0, 1.0))

    # 2. Segmentation YOLO26n-seg (masque pixel exact du défaut)
    global_mask = np.zeros((h, w), dtype=np.uint8)
    max_seg_conf = 0.0

    if is_defective and seg_model is not None:
        seg_res = seg_model.predict(source=image, conf=seg_conf, verbose=False)[0]
        if seg_res.boxes is not None and len(seg_res.boxes) > 0:
            confs = _to_numpy(seg_res.boxes.conf).astype(np.float32)
            max_seg_conf = float(np.max(confs))

            if seg_res.masks is not None and seg_res.masks.data is not None:
                masks_np = _to_numpy(seg_res.masks.data)
                for raw_m in masks_np:
                    m_resized = cv2.resize(
                        raw_m.astype(np.float32),
                        (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    global_mask[m_resized > 0.5] = 255
            elif hasattr(seg_res.boxes, "xyxy") and seg_res.boxes.xyxy is not None:
                for box in _to_numpy(seg_res.boxes.xyxy):
                    bx1, by1, bx2, by2 = [int(round(v)) for v in box]
                    bx1, by1 = max(0, bx1), max(0, by1)
                    bx2, by2 = min(w, bx2), min(h, by2)
                    if bx2 > bx1 and by2 > by1:
                        global_mask[by1:by2, bx1:bx2] = 255

    image_label = 1 if is_defective else 0
    image_score = float(np.clip(max(cls_anomaly, max_seg_conf), 0.0, 1.0))
    defect_type = pred_class if is_defective else "good"

    # Masque binaire 3 canaux {0, 255} (identique à PatchCore et YOLO11n)
    mask_image = cv2.cvtColor(global_mask, cv2.COLOR_GRAY2BGR)

    # Superposition rouge semi-transparente (BGR pour cv2.imencode / ui/app.py)
    overlay_image = image.copy()
    defect_pixels = global_mask > 0
    if np.any(defect_pixels):
        overlay_image[defect_pixels] = np.clip(
            0.50 * overlay_image[defect_pixels].astype(np.float32) + 0.50 * OVERLAY_COLOR_BGR,
            0,
            255,
        ).astype(np.uint8)

    return image_label, image_score, defect_type, mask_image, overlay_image
