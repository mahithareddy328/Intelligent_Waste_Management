"""
data_loader.py — Optimized dataset pipeline
Changes from baseline:
  - Reads from the proper pre-split train/val/test folder structure
    instead of splitting raw batches (which was non-deterministic
    across environments and leaked data between splits).
  - Exposes compute_class_weights() for handling class imbalance.
  - All splits are label_mode='categorical' and prefetched with AUTOTUNE.
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

TRAIN_DIR = os.path.join(PROJECT_DIR, "dataset", "train")
VAL_DIR   = os.path.join(PROJECT_DIR, "dataset", "val")
TEST_DIR  = os.path.join(PROJECT_DIR, "dataset", "test")


def create_datasets():
    """
    Return (train_ds, val_ds, test_ds, class_names) from the pre-split
    directory tree dataset/train | val | test.
    """
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=True,
        seed=42,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds   = val_ds.prefetch(AUTOTUNE)
    test_ds  = test_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names


def compute_class_weights(train_ds, class_names):
    """
    Compute class weights from the training set to counter imbalance.
    Returns a dict {class_index: weight} suitable for model.fit().
    """
    all_labels = []
    for _, labels in train_ds:
        all_labels.extend(np.argmax(labels.numpy(), axis=1))

    all_labels = np.array(all_labels)
    classes    = np.arange(len(class_names))

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=all_labels,
    )

    return dict(enumerate(weights))
