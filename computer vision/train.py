"""Train a YOLO26n classification model on the prepared bottle dataset."""

from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    root = Path(__file__).resolve().parent
    data_dir = root / "bottle_cls"
    weights = root / "yolo26n-cls.pt"

    model = YOLO(str(weights))
    results = model.train(
        data=str(data_dir),
        epochs=30,
        imgsz=256,
        batch=16,
        patience=10,
        device="cpu",
        workers=0,
        degrees=15.0,
        fliplr=0.5,
        flipud=0.5,
        project=str(root / "runs" / "classify"),
        name="bottle_yolo26n",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights saved at: {best_weights}")


if __name__ == "__main__":
    main()
