"""Prepare a YOLO segmentation dataset (bottle_seg) from bottle/ images and ground_truth masks."""

from pathlib import Path
import random
import shutil

import cv2

DEFECT_CLASSES = ("broken_large", "broken_small", "contamination")
CLASS_TO_ID = {name: idx for idx, name in enumerate(DEFECT_CLASSES)}
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
DEFECT_TRAIN_REPEAT = 4
MAX_GOOD_TRAIN = 60
MIN_CONTOUR_AREA = 10.0


def mask_to_yolo_polygons(mask_path: Path, class_id: int) -> list[str]:
    """Convert a binary PNG mask into YOLO polygon label lines."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")

    h, w = mask.shape[:2]
    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    lines: list[str] = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue
        # Simplify polygon slightly while preserving shape
        epsilon = 0.002 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            approx = contour
        if len(approx) < 3:
            continue

        coords: list[str] = []
        for point in approx.reshape(-1, 2):
            x = min(max(float(point[0]) / w, 0.0), 1.0)
            y = min(max(float(point[1]) / h, 0.0), 1.0)
            coords.append(f"{x:.6f} {y:.6f}")
        lines.append(f"{class_id} " + " ".join(coords))

    return lines


def split_list(items: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], list[Path]]:
    """Shuffle and split a list into train, val, and test subsets."""
    shuffled = items.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * TRAIN_RATIO)
    n_val = max(1, int(n * VAL_RATIO))
    return shuffled[:n_train], shuffled[n_train : n_train + n_val], shuffled[n_train + n_val :]


def main() -> None:
    root = Path(__file__).resolve().parent
    source_root = root / "bottle"
    target_root = root / "bottle_seg"

    if target_root.exists():
        shutil.rmtree(target_root)

    for split in ("train", "val", "test"):
        (target_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)

    # 1. Process defective classes with ground_truth masks
    for cls in DEFECT_CLASSES:
        cls_id = CLASS_TO_ID[cls]
        img_paths = sorted((source_root / "test" / cls).glob("*.png"))
        train_items, val_items, test_items = split_list(img_paths, rng)
        splits = {"train": train_items, "val": val_items, "test": test_items}

        for split_name, paths in splits.items():
            repeats = DEFECT_TRAIN_REPEAT if split_name == "train" else 1
            for src_img in paths:
                mask_path = source_root / "ground_truth" / cls / f"{src_img.stem}_mask.png"
                label_lines = mask_to_yolo_polygons(mask_path, cls_id)
                label_text = "\n".join(label_lines) + ("\n" if label_lines else "")

                for rep in range(repeats):
                    suffix = f"_rep{rep}" if repeats > 1 else ""
                    stem = f"{cls}_{src_img.stem}{suffix}"
                    shutil.copy2(src_img, target_root / "images" / split_name / f"{stem}{src_img.suffix}")
                    (target_root / "labels" / split_name / f"{stem}.txt").write_text(label_text, encoding="utf-8")

        print(f"  {cls:15s}: train={len(train_items)} (x{DEFECT_TRAIN_REPEAT}), val={len(val_items)}, test={len(test_items)}")

    # 2. Process 'good' images as background (empty label files)
    good_paths = sorted((source_root / "train" / "good").glob("*.png")) + sorted((source_root / "test" / "good").glob("*.png"))
    train_good, val_good, test_good = split_list(good_paths, rng)
    train_good = train_good[:MAX_GOOD_TRAIN]
    good_splits = {"train": train_good, "val": val_good, "test": test_good}

    for split_name, paths in good_splits.items():
        for src_img in paths:
            origin = src_img.parent.parent.name
            stem = f"good_{origin}_{src_img.stem}"
            shutil.copy2(src_img, target_root / "images" / split_name / f"{stem}{src_img.suffix}")
            (target_root / "labels" / split_name / f"{stem}.txt").write_text("", encoding="utf-8")

    print(f"  {'good':15s}: train={len(train_good)}, val={len(val_good)}, test={len(test_good)}")

    # 3. Write data.yaml
    yaml_content = (
        f"path: {target_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: broken_large\n"
        "  1: broken_small\n"
        "  2: contamination\n"
    )
    (target_root / "data.yaml").write_text(yaml_content, encoding="utf-8")
    print("Dataset ready:", target_root / "data.yaml")


if __name__ == "__main__":
    main()
