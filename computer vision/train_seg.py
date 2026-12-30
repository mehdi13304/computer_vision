"""Train a YOLO26n segmentation model on the bottle_seg dataset."""

from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parent
    data_yaml = root / "bottle_seg" / "data.yaml"
    weights = root / "yolo26n-seg.pt"

    model = YOLO(str(weights))
    results = model.train(
        data=str(data_yaml),
        epochs=40,
        imgsz=256,
        batch=8,
        patience=12,
        device="cpu",
        workers=0,
        degrees=15.0,
        fliplr=0.5,
        flipud=0.5,
        project=str(root / "runs" / "segment"),
        name="bottle_yolo26n_seg",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nSegmentation training complete. Best weights: {best_weights}")


if __name__ == "__main__":
    main()
