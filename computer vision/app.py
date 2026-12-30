"""Streamlit web interface for bottle inspection: classification, defect mask, and anomaly score."""

from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO

from predict import DEFAULT_WEIGHTS, classify_image

SEG_WEIGHTS = Path(__file__).resolve().parent / "runs" / "segment" / "bottle_yolo26n_seg" / "weights" / "best.pt"

st.set_page_config(page_title="Inspection Bouteille - YOLO26n", layout="wide")

DEFECT_NAMES_FR = {
    "broken_large": "Cassure large (broken_large)",
    "broken_small": "Petite cassure (broken_small)",
    "contamination": "Contamination (contamination)",
}


@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    """Load and cache a YOLO model."""
    return YOLO(weights_path)


def run_segmentation(image_path: Path, seg_model: YOLO, conf: float = 0.25) -> dict[str, object]:
    """Run YOLO26n-seg on an image and return overlay image, defect area %, and anomaly score."""
    results = seg_model.predict(source=str(image_path), conf=conf, verbose=False)
    res = results[0]

    orig_bgr = res.orig_img
    h, w = orig_bgr.shape[:2]
    total_pixels = float(h * w)

    # Annotated image with mask + box from Ultralytics (BGR -> RGB)
    annotated_rgb = cv2.cvtColor(res.plot(labels=True, boxes=True, masks=True), cv2.COLOR_BGR2RGB)

    mask_union = np.zeros((h, w), dtype=bool)
    detections: list[dict[str, object]] = []

    if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
        masks_data = res.masks.data.cpu().numpy()
        boxes_cls = res.boxes.cls.cpu().numpy()
        boxes_conf = res.boxes.conf.cpu().numpy()

        for idx, raw_mask in enumerate(masks_data):
            resized = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            mask_union |= resized
            cls_name = res.names[int(boxes_cls[idx])]
            area_pct = (float(resized.sum()) / total_pixels) * 100.0
            detections.append(
                {
                    "class": cls_name,
                    "confidence": float(boxes_conf[idx]),
                    "area_pct": area_pct,
                }
            )

    total_area_pct = (float(mask_union.sum()) / total_pixels) * 100.0
    max_seg_conf = max((float(d["confidence"]) for d in detections), default=0.0)

    return {
        "annotated_rgb": annotated_rgb,
        "detections": detections,
        "total_area_pct": total_area_pct,
        "max_seg_conf": max_seg_conf,
    }


def compute_anomaly_score(cls_result: dict[str, object], seg_result: dict[str, object] | None) -> float:
    """Compute an overall anomaly score in [0, 100] from classification probabilities and segmentation."""
    probs: dict[str, float] = cls_result["probabilities"]  # type: ignore[assignment]
    # Anomaly probability = 1 - P(good)
    cls_anomaly = (1.0 - float(probs.get("good", 0.0))) * 100.0
    if seg_result is None:
        return cls_anomaly
    seg_conf = float(seg_result["max_seg_conf"]) * 100.0
    return max(cls_anomaly, seg_conf)


def show_prediction(image_path: Path, cls_model: YOLO, seg_model: YOLO | None) -> None:
    """Display original image, predicted defect mask, anomaly score, and class probabilities."""
    cls_result = classify_image(cls_model, image_path)
    seg_result = run_segmentation(image_path, seg_model) if seg_model is not None else None
    anomaly_score = compute_anomaly_score(cls_result, seg_result)

    if seg_result is not None:
        col1, col2, col3 = st.columns([1, 1, 1.1])
        with col1:
            st.image(Image.open(image_path), caption="Image originale", use_container_width=True)
        with col2:
            st.image(seg_result["annotated_rgb"], caption="Masque détecté (YOLO26n-seg)", use_container_width=True)
        info_col = col3
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.image(Image.open(image_path), caption=image_path.name, use_container_width=True)
        info_col = col2

    with info_col:
        st.subheader("Résultat")
        conf_pct = float(cls_result["confidence"]) * 100.0
        if cls_result["status"] == "normal":
            st.success(f"**NORMAL** (`good`)\n\nConfiance : **{conf_pct:.1f} %**")
        else:
            defect_key = str(cls_result["defect_type"])
            defect_label = DEFECT_NAMES_FR.get(defect_key, defect_key)
            st.error(f"**DÉFECTUEUSE**\n\nType : **{defect_label}**\n\nConfiance : **{conf_pct:.1f} %**")

        m1, m2 = st.columns(2)
        m1.metric("Score d'anomalie", f"{anomaly_score:.1f} %")
        if seg_result is not None:
            m2.metric("Surface du défaut", f"{float(seg_result['total_area_pct']):.2f} %")

        if seg_result is not None and seg_result["detections"]:
            st.markdown("**Zones détectées :**")
            for det in seg_result["detections"]:  # type: ignore[attr-defined]
                st.write(
                    f"- `{det['class']}` : confiance **{float(det['confidence']) * 100:.1f} %**, "
                    f"surface **{float(det['area_pct']):.2f} %**"
                )

        st.markdown("**Probabilités par classe :**")
        probs: dict[str, float] = cls_result["probabilities"]  # type: ignore[assignment]
        for cls_name, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            st.progress(prob, text=f"{cls_name}: {prob * 100:.1f} %")


def main() -> None:
    st.title("Inspection de Bouteilles (YOLO26n)")
    st.write(
        "Importez une image ou choisissez un exemple du jeu de test pour afficher le statut "
        "(**normal** / **défectueuse**), le **masque du défaut** et le **score d'anomalie**."
    )

    if not DEFAULT_WEIGHTS.exists():
        st.error(f"Modèle de classification introuvable : `{DEFAULT_WEIGHTS}`. Lancez d'abord `python train.py`.")
        return

    cls_model = load_model(str(DEFAULT_WEIGHTS))
    seg_model = load_model(str(SEG_WEIGHTS)) if SEG_WEIGHTS.exists() else None
    if seg_model is None:
        st.info("Modèle de segmentation (`yolo26n-seg`) non trouvé — affichage de la classification seule.")

    tab_upload, tab_sample = st.tabs(["Importer une image", "Tester sur le dataset"])

    with tab_upload:
        uploaded = st.file_uploader("Choisir une image de bouteille", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = Path(tmp.name)
            try:
                show_prediction(tmp_path, cls_model, seg_model)
            finally:
                tmp_path.unlink(missing_ok=True)

    with tab_sample:
        test_root = Path(__file__).resolve().parent / "bottle_cls" / "test"
        if not test_root.exists():
            st.warning("Dossier `bottle_cls/test` introuvable.")
        else:
            classes = sorted(p.name for p in test_root.iterdir() if p.is_dir())
            selected_cls = st.selectbox("Classe réelle (jeu de test)", classes)
            images = sorted((test_root / selected_cls).glob("*.png"))
            selected_img = st.selectbox("Image", images, format_func=lambda p: p.name)
            if selected_img is not None:
                show_prediction(selected_img, cls_model, seg_model)


if __name__ == "__main__":
    main()
