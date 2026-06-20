"""
train.py — Optimized training pipeline
Changes from baseline:
  - Uses pre-split train/val/test folders (via updated data_loader.py)
    instead of random batch-level splits from the raw directory.
  - Applies class_weight to model.fit() to handle trash underrepresentation
    (95 train samples vs 415 for paper).
  - Correctly passes fine_tune_at=100 through get_model() (bug was that
    the old get_model() signature silently dropped the kwarg).
  - Phase-1 uses frozen base (fine_tune_at=None) with lr=1e-4.
  - Phase-2 unfreezes top layers (fine_tune_at=100) with lr=1e-5.
  - EarlyStopping patience raised to 7 to allow fine-tuning to settle.
  - Saves ONLY the single best-performing checkpoint (best_waste_classifier.keras).
  - Training history saved as JSON for reproducibility / baseline comparison.
"""

import json
import os
import time

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe in all envs
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data_loader import create_datasets, compute_class_weights
from model import get_model

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

MODEL_DIR        = os.path.join(PROJECT_DIR, "models")
MODEL_PATH       = os.path.join(MODEL_DIR, "final_waste_model.keras")
LEGACY_MODEL_PATH = os.path.join(MODEL_DIR, "waste_classifier.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
HISTORY_PATH     = os.path.join(MODEL_DIR, "training_history.json")
PLOT_PATH        = os.path.join(MODEL_DIR, "training_curves.png")

os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────
PHASE1_EPOCHS  = 15   # frozen base
PHASE2_EPOCHS  = 15   # fine-tuning top layers
FINE_TUNE_AT   = 100  # unfreeze MobileNetV2 layers from index 100 onward

# ─────────────────────────────────────────
# DATA
# ─────────────────────────────────────────
print("\n" + "="*60)
print("  INTELLIGENT WASTE CLASSIFIER — OPTIMIZED TRAINING")
print("="*60)

train_ds, val_ds, test_ds, class_names = create_datasets()
num_classes = len(class_names)

print(f"\n  Classes ({num_classes}): {class_names}")
print(f"  Train batches : {tf.data.experimental.cardinality(train_ds).numpy()}")
print(f"  Val batches   : {tf.data.experimental.cardinality(val_ds).numpy()}")
print(f"  Test batches  : {tf.data.experimental.cardinality(test_ds).numpy()}")

# Save class names
with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
    json.dump(class_names, f)
print(f"  Saved class names → {CLASS_NAMES_PATH}")

# Class weights to counter imbalance
class_weights = compute_class_weights(train_ds, class_names)
print(f"\n  Class weights (imbalance correction):")
for idx, w in class_weights.items():
    print(f"    {class_names[idx]:12s}: {w:.4f}")

# ─────────────────────────────────────────
# PHASE 1 — Train head, frozen backbone
# ─────────────────────────────────────────
print("\n" + "-"*60)
print("  PHASE 1 — Training classification head (frozen backbone)")
print("-"*60)

model = get_model("mobilenetv2", num_classes, fine_tune_at=None)
model.summary(line_length=90, show_trainable=True)

callbacks_phase1 = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=7,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1,
    ),
]

t0 = time.time()
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks_phase1,
    verbose=1,
)
phase1_time = time.time() - t0
print(f"\n  Phase 1 complete in {phase1_time/60:.1f} min")

# ─────────────────────────────────────────
# PHASE 2 — Fine-tune top backbone layers
# ─────────────────────────────────────────
print("\n" + "-"*60)
print(f"  PHASE 2 — Fine-tuning backbone from layer {FINE_TUNE_AT}")
print("-"*60)

# Locate the MobileNetV2 sub-model and unfreeze top layers
base_model = next(
    (l for l in model.layers
     if isinstance(l, tf.keras.Model) and "mobilenetv2" in l.name.lower()),
    None,
)

if base_model is not None:
    base_model.trainable = True
    for layer in base_model.layers[:FINE_TUNE_AT]:
        layer.trainable = False

    trainable_count = sum(1 for l in base_model.layers if l.trainable)
    print(f"  Unfroze {trainable_count} layers in backbone")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    callbacks_phase2 = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-8,
            verbose=1,
        ),
    ]

    t0 = time.time()
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=PHASE1_EPOCHS + PHASE2_EPOCHS,
        initial_epoch=len(history1.epoch),
        class_weight=class_weights,
        callbacks=callbacks_phase2,
        verbose=1,
    )
    phase2_time = time.time() - t0
    print(f"\n  Phase 2 complete in {phase2_time/60:.1f} min")

    # Merge histories
    combined = {}
    for key in history1.history:
        combined[key] = history1.history[key] + history2.history.get(key, [])
else:
    print("  WARNING: MobileNetV2 sub-model not found — skipping fine-tuning")
    combined = history1.history

# ─────────────────────────────────────────
# SAVE HISTORY & PLOT
# ─────────────────────────────────────────
with open(HISTORY_PATH, "w") as f:
    json.dump(combined, f, indent=2)
print(f"\n  Saved training history → {HISTORY_PATH}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(combined["accuracy"],     label="Train Acc",  color="steelblue")
axes[0].plot(combined["val_accuracy"], label="Val Acc",    color="tomato")
axes[0].axvline(PHASE1_EPOCHS - 1, linestyle="--", color="gray", alpha=0.6, label="Fine-tune start")
axes[0].set_title("Accuracy", fontsize=13)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(combined["loss"],     label="Train Loss", color="steelblue")
axes[1].plot(combined["val_loss"], label="Val Loss",   color="tomato")
axes[1].axvline(PHASE1_EPOCHS - 1, linestyle="--", color="gray", alpha=0.6, label="Fine-tune start")
axes[1].set_title("Loss", fontsize=13)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150)
plt.close()
print(f"  Saved training curves → {PLOT_PATH}")

# ─────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────
best_val_acc = max(combined.get("val_accuracy", [0]))
best_epoch   = combined["val_accuracy"].index(best_val_acc) + 1

print("\n" + "="*60)
print("  TRAINING COMPLETE")
print(f"  Best val accuracy : {best_val_acc:.4f}  (epoch {best_epoch})")
print(f"  Model saved       : {MODEL_PATH}")
print("="*60)
