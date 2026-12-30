"""Evaluate the trained YOLO26n bottle classifier on the held-out test split."""

from collections import Counter, defaultdict
from pathlib import Path
from ultralytics import YOLO

CLASSES = ("good", "broken_large", "broken_small", "contamination")


def main() -> None:
    root = Path(__file__).resolve().parent
    weights = root / "runs" / "classify" / "bottle_yolo26n" / "weights" / "best.pt"
    test_dir = root / "bottle_cls" / "test"

    model = YOLO(str(weights))

    total = 0
    correct = 0
    binary_total = 0
    binary_correct = 0
    per_class_total: Counter[str] = Counter()
    per_class_correct: Counter[str] = Counter()
    confusion: dict[str, Counter[str]] = defaultdict(Counter)

    for true_cls in CLASSES:
        cls_dir = test_dir / true_cls
        for img_path in sorted(cls_dir.glob("*.png")):
            results = model.predict(source=str(img_path), verbose=False)
            probs = results[0].probs
            pred_cls = results[0].names[int(probs.top1)]

            total += 1
            per_class_total[true_cls] += 1
            confusion[true_cls][pred_cls] += 1
            if pred_cls == true_cls:
                correct += 1
                per_class_correct[true_cls] += 1

            true_normal = true_cls == "good"
            pred_normal = pred_cls == "good"
            binary_total += 1
            if true_normal == pred_normal:
                binary_correct += 1

    print(f"Test images: {total}")
    print(f"4-class Top-1 Accuracy: {correct}/{total} ({100.0 * correct / total:.2f}%)")
    print(f"Normal vs Defectueuse Accuracy: {binary_correct}/{binary_total} ({100.0 * binary_correct / binary_total:.2f}%)")
    print("\nPer-class accuracy:")
    for cls in CLASSES:
        n = per_class_total[cls]
        c = per_class_correct[cls]
        acc = (100.0 * c / n) if n else 0.0
        print(f"  {cls:15s}: {c}/{n} ({acc:.1f}%)")

    print("\nConfusion matrix (rows=true, cols=pred):")
    header = "true \\ pred".ljust(16) + "".join(c.ljust(15) for c in CLASSES)
    print(header)
    for true_cls in CLASSES:
        row = true_cls.ljust(16) + "".join(str(confusion[true_cls][pred_cls]).ljust(15) for pred_cls in CLASSES)
        print(row)


if __name__ == "__main__":
    main()
