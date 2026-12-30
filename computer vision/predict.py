"""Inference script for bottle defect classification using the trained YOLO26n model."""

import argparse
from pathlib import Path
from ultralytics import YOLO

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "runs" / "classify" / "bottle_yolo26n" / "weights" / "best.pt"

DEFECT_LABELS = {
    "broken_large": "broken_large",
    "broken_small": "broken_small",
    "contamination": "contamination",
}


def classify_image(model: YOLO, image_path: Path) -> dict[str, object]:
    """Run classification on a single image and return structured normal/defective output."""
    results = model.predict(source=str(image_path), verbose=False)
    probs = results[0].probs
    top_idx = int(probs.top1)
    top_conf = float(probs.top1conf)
    pred_class = results[0].names[top_idx]

    is_normal = pred_class == "good"
    all_probs = {results[0].names[i]: float(p) for i, p in enumerate(probs.data.tolist())}
    return {
        "image": str(image_path),
        "status": "normal" if is_normal else "defectueuse",
        "defect_type": None if is_normal else DEFECT_LABELS.get(pred_class, pred_class),
        "predicted_class": pred_class,
        "confidence": top_conf,
        "probabilities": all_probs,
    }


def format_prediction(pred: dict[str, object]) -> str:
    """Format a prediction dictionary as a clear French summary line."""
    conf_pct = float(pred["confidence"]) * 100.0
    if pred["status"] == "normal":
        return f"{Path(str(pred['image'])).name}: NORMAL (good) - confiance: {conf_pct:.1f}%"
    return (
        f"{Path(str(pred['image'])).name}: DEFECTUEUSE -> {pred['defect_type']} "
        f"(confiance: {conf_pct:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Classifier une image de bouteille (normal ou defectueuse).")
    parser.add_argument("source", type=Path, help="Chemin vers une image ou un dossier d'images")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Chemin vers best.pt")
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Modele introuvable: {args.weights}. Lancez d'abord train.py.")

    model = YOLO(str(args.weights))
    source: Path = args.source

    if source.is_file():
        images = [source]
    elif source.is_dir():
        images = sorted(
            p for p in source.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
    else:
        raise FileNotFoundError(f"Source introuvable: {source}")

    if not images:
        print("Aucune image trouvee.")
        return

    for img_path in images:
        pred = classify_image(model, img_path)
        print(format_prediction(pred))


if __name__ == "__main__":
    main()
