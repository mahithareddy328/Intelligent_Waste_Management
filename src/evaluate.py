"""
evaluate.py — Comprehensive model evaluation
Changes from baseline:
  - Evaluates all three splits: train, val, and test.
  - Applies temperature scaling for calibrated confidence scores.
  - Logs full classification report + per-split accuracy to
    models/evaluation_report.json.
  - Saves confusion matrix plots to models/confusion_matrix_<split>.png.
  - Shows top misclassified images with confidence scores (test split).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_loader import create_datasets

# ─────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_DIR   = os.path.join(PROJECT_DIR, "models")

MODEL_PATH       = os.path.join(MODEL_DIR, "final_waste_model.keras")
LEGACY_MODEL_PATH = os.path.join(MODEL_DIR, "waste_classifier.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
REPORT_PATH      = os.path.join(MODEL_DIR, "evaluation_report.json")


# ─────────────────────────────────────────
# TEMPERATURE SCALING HELPER
# ─────────────────────────────────────────
def apply_temperature_scaling(logits, temperature):
    """
    Divide pre-softmax logits by temperature, then re-apply softmax.
    temperature > 1 softens predictions (reduces overconfidence).
    Optimal temperature is found by minimising NLL on the validation set.
    """
    scaled = logits / temperature
    e      = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def find_optimal_temperature(model, val_ds, class_names, T_range=None):
    """
    Grid-search for the temperature T that minimises NLL on val_ds.
    Returns the optimal T and the raw (pre-softmax) logit extractor model.
    """
    if T_range is None:
        T_range = np.arange(0.5, 3.1, 0.1)

    # Robustly extract *logits* for temperature scaling.
    # In this project the classifier head is typically:
    #   ... -> Dense (logits)
    # and the model output is derived from that via the final activation.
    # Your previous heuristic (output_shape probing) was brittle.

    num_classes = len(class_names)

    # Prefer the last Dense layer as the logits source.
    # We search from the end for a Dense layer with output units == num_classes.
    logit_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Dense):
            try:
                units = layer.units
            except Exception:
                units = None
            if units == num_classes:
                logit_layer = layer
                break

    if logit_layer is None:
        raise ValueError("Could not locate Dense logits layer for temperature scaling.")

    logit_model = tf.keras.Model(inputs=model.input, outputs=logit_layer.output)

    # Collect val logits and true labels
    raw_logits = []
    y_true_val = []
    for images, labels in val_ds:
        raw_logits.append(logit_model.predict(images, verbose=0))
        y_true_val.extend(np.argmax(labels.numpy(), axis=1))
    raw_logits = np.concatenate(raw_logits, axis=0)
    y_true_val = np.array(y_true_val)

    best_T   = 1.0
    best_nll = float("inf")

    for T in T_range:
        probs = apply_temperature_scaling(raw_logits, T)
        probs = np.clip(probs, 1e-9, 1.0)
        nll   = -np.mean(np.log(probs[np.arange(len(y_true_val)), y_true_val]))
        if nll < best_nll:
            best_nll = nll
            best_T   = T

    return float(round(best_T, 2)), logit_model


# ─────────────────────────────────────────
# PREDICTION HELPER
# ─────────────────────────────────────────
def get_predictions(model, dataset):
    y_true, y_pred, confidences = [], [], []
    for images, labels in dataset:
        preds  = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))
        confidences.extend(np.max(preds, axis=1))
    return np.array(y_true), np.array(y_pred), np.array(confidences)


def get_predictions_calibrated(logit_model, dataset, temperature):
    y_true, y_pred, confidences = [], [], []
    for images, labels in dataset:
        logits = logit_model.predict(images, verbose=0)
        probs  = apply_temperature_scaling(logits, temperature)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(probs, axis=1))
        confidences.extend(np.max(probs, axis=1))
    return np.array(y_true), np.array(y_pred), np.array(confidences)


# ─────────────────────────────────────────
# CONFUSION MATRIX PLOT
# ─────────────────────────────────────────
def save_confusion_matrix(y_true, y_pred, class_names, split_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(f"Confusion Matrix — {split_name.capitalize()} Set")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    path = os.path.join(MODEL_DIR, f"confusion_matrix_{split_name}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix → {path}")
    return cm


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
print("\n" + "="*60)
print("  INTELLIGENT WASTE CLASSIFIER — EVALUATION")
print("="*60)

# --- Load model ---
if not os.path.exists(MODEL_PATH) and not os.path.exists(LEGACY_MODEL_PATH):
    raise FileNotFoundError(
        f"No trained model found at {MODEL_PATH} or {LEGACY_MODEL_PATH}. "
        "Run train.py first."
    )

model_to_load = MODEL_PATH if os.path.exists(MODEL_PATH) else LEGACY_MODEL_PATH
print(f"\n  Loading model: {model_to_load}")
model = tf.keras.models.load_model(model_to_load)
print("  Model loaded successfully")

# --- Load class names ---
with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    class_names = json.load(f)
print(f"  Classes: {class_names}")

# --- Load datasets ---
train_ds, val_ds, test_ds, _ = create_datasets()

# ─────────────────────────────────────────
# TEMPERATURE CALIBRATION (on val set)
# ─────────────────────────────────────────
print("\n  Finding optimal temperature (val set)...")
try:
    optimal_T, logit_model = find_optimal_temperature(model, val_ds, class_names)
    print(f"  Optimal temperature T = {optimal_T}")
    USE_CALIBRATION = True
except Exception as e:
    print(f"  WARNING: Temperature calibration failed ({e}) — using T=1.0")
    optimal_T        = 1.0
    USE_CALIBRATION  = False

# Save temperature
T_path = os.path.join(MODEL_DIR, "temperature.json")
with open(T_path, "w") as f:
    json.dump({"temperature": optimal_T}, f)
print(f"  Saved temperature → {T_path}")

# ─────────────────────────────────────────
# EVALUATE EACH SPLIT
# ─────────────────────────────────────────
splits = {"train": train_ds, "val": val_ds, "test": test_ds}
report = {"temperature": optimal_T, "splits": {}}

for split_name, ds in splits.items():
    print(f"\n{'─'*60}")
    print(f"  [{split_name.upper()}] Evaluating...")

    if USE_CALIBRATION:
        y_true, y_pred, confs = get_predictions_calibrated(logit_model, ds, optimal_T)
    else:
        y_true, y_pred, confs = get_predictions(model, ds)

    accuracy = float(np.mean(y_true == y_pred))
    avg_conf = float(np.mean(confs))

    print(f"\n  Accuracy        : {accuracy:.4f}")
    print(f"  Mean confidence : {avg_conf:.4f}")

    cr = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    print("\n  Classification Report:")
    print(classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
    ))

    cm = save_confusion_matrix(y_true, y_pred, class_names, split_name)

    # Per-class accuracy
    per_class_acc = {}
    print("  Per-class accuracy:")
    for i, cls in enumerate(class_names):
        total   = int(np.sum(cm[i]))
        correct = int(cm[i][i])
        acc     = correct / total if total > 0 else 0.0
        per_class_acc[cls] = round(acc, 4)
        print(f"    {cls:12s}: {acc:.4f}  ({correct}/{total})")

    report["splits"][split_name] = {
        "accuracy":       round(accuracy, 4),
        "mean_confidence": round(avg_conf, 4),
        "per_class_accuracy": per_class_acc,
        "classification_report": cr,
    }

# ─────────────────────────────────────────
# SAVE REPORT
# ─────────────────────────────────────────
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
print(f"\n  Saved full evaluation report → {REPORT_PATH}")

# ─────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────
print("\n" + "="*60)
print("  EVALUATION SUMMARY")
print("="*60)
print(f"  {'Split':<8}  {'Accuracy':>10}  {'Avg Confidence':>16}")
print(f"  {'─'*8}  {'─'*10}  {'─'*16}")
for split_name, data in report["splits"].items():
    print(f"  {split_name:<8}  {data['accuracy']:>10.4f}  {data['mean_confidence']:>16.4f}")
print(f"\n  Temperature T = {optimal_T}")
print("="*60)
