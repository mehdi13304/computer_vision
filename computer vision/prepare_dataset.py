"""Prepare a stratified train/val/test classification dataset from the MVTec bottle dataset."""

from pathlib import Path
import random
import shutil

CLASSES = ("good", "broken_large", "broken_small", "contamination")
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# Oversample minority defect classes in train split only so each epoch sees balanced gradients.
DEFECT_TRAIN_REPEAT = 4


def collect_images(source_root: Path) -> dict[str, list[Path]]:
    """Collect image paths per class from bottle/train and bottle/test."""
    images_by_class: dict[str, list[Path]] = {cls: [] for cls in CLASSES}

    for split in ("train", "test"):
        split_dir = source_root / split
        if not split_dir.exists():
            continue
        for cls in CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for img_path in sorted(cls_dir.glob("*.png")):
                # Prefix with split name when copying to avoid filename collisions (e.g., train/good/000.png vs test/good/000.png)
                images_by_class[cls].append(img_path)

    return images_by_class


def split_list(items: list[Path], rng: random.Random) -> tuple[list[Path], list[Path], list[Path]]:
    """Shuffle and split a list into train, val, and test subsets."""
    shuffled = items.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * TRAIN_RATIO)
    n_val = max(1, int(n * VAL_RATIO))
    train_items = shuffled[:n_train]
    val_items = shuffled[n_train : n_train + n_val]
    test_items = shuffled[n_train + n_val :]
    return train_items, val_items, test_items


def main() -> None:
    root = Path(__file__).resolve().parent
    source_root = root / "bottle"
    target_root = root / "bottle_cls"

    if target_root.exists():
        shutil.rmtree(target_root)

    rng = random.Random(SEED)
    images_by_class = collect_images(source_root)

    print("Preparing dataset in:", target_root)
    for cls, paths in images_by_class.items():
        train_items, val_items, test_items = split_list(paths, rng)
        splits = {
            "train": train_items,
            "val": val_items,
            "test": test_items,
        }

        for split_name, split_paths in splits.items():
            out_dir = target_root / split_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            repeats = DEFECT_TRAIN_REPEAT if (split_name == "train" and cls != "good") else 1

            for src_path in split_paths:
                origin_split = src_path.parent.parent.name
                base_name = f"{origin_split}_{src_path.stem}"
                for rep in range(repeats):
                    suffix = f"_rep{rep}" if repeats > 1 else ""
                    dst_path = out_dir / f"{base_name}{suffix}{src_path.suffix}"
                    shutil.copy2(src_path, dst_path)

        print(
            f"  {cls:15s} -> total={len(paths):3d} | "
            f"train={len(train_items):3d} (copied={len(train_items) * (DEFECT_TRAIN_REPEAT if cls != 'good' else 1):3d}) | "
            f"val={len(val_items):2d} | test={len(test_items):2d}"
        )


if __name__ == "__main__":
    main()
