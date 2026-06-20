import os
import shutil
import random
from pathlib import Path

random.seed(42)

RAW_DATASET = "dataset/raw"
TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"
TEST_DIR = "dataset/test"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def create_directory_structure(classes):
    """
    Creates train/val/test folders for each class.
    """

    for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        os.makedirs(folder, exist_ok=True)

        for cls in classes:
            os.makedirs(os.path.join(folder, cls), exist_ok=True)


def split_dataset():
    classes = [
        d for d in os.listdir(RAW_DATASET)
        if os.path.isdir(os.path.join(RAW_DATASET, d))
    ]

    create_directory_structure(classes)

    for cls in classes:

        class_path = os.path.join(RAW_DATASET, cls)

        images = [
            img for img in os.listdir(class_path)
            if img.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        random.shuffle(images)

        total = len(images)

        train_end = int(total * TRAIN_RATIO)
        val_end = train_end + int(total * VAL_RATIO)

        train_images = images[:train_end]
        val_images = images[train_end:val_end]
        test_images = images[val_end:]

        for img in train_images:
            shutil.copy(
                os.path.join(class_path, img),
                os.path.join(TRAIN_DIR, cls, img)
            )

        for img in val_images:
            shutil.copy(
                os.path.join(class_path, img),
                os.path.join(VAL_DIR, cls, img)
            )

        for img in test_images:
            shutil.copy(
                os.path.join(class_path, img),
                os.path.join(TEST_DIR, cls, img)
            )

        print(
            f"{cls}: "
            f"Train={len(train_images)} "
            f"Val={len(val_images)} "
            f"Test={len(test_images)}"
        )


if __name__ == "__main__":
    split_dataset()