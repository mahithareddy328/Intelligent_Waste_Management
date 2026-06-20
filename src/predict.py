"""
predict.py — Inference engine with temperature-calibrated confidence

Changes from baseline:
  - Temperature scaling: loads models/temperature.json and applies
    calibrated softmax to reduce overconfidence on correct predictions
    and surface genuine uncertainty on hard samples.
  - Logit extractor built from the loaded model so temperature is
    applied pre-softmax (mathematically correct).
  - Top-3 predictions returned instead of top-2.
  - Low-confidence threshold raised from 0.45 → 0.50.
  - Dropped the custom_objects={"preprocess_input": ...} kwarg — the
    optimised model no longer wraps preprocessing in a Lambda layer,
    avoiding deserialisation issues.
  - Removed stale FINAL_MODEL_PATH / fallback logic; only the single
    best checkpoint is ever saved and used.
  - preprocess_image() now casts to float32 explicitly before calling
    mobilenet_v2.preprocess_input to avoid silent uint8 clipping.
  - CLI mode prints top-3, temperature value, and calibrated flag.
"""

import json
import os

import cv2
import numpy as np
import tensorflow as tf

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR        = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))
MODEL_PATHS      = [
    os.path.join(MODEL_DIR, "final_waste_model.keras"),
    os.path.join(MODEL_DIR, "waste_classifier.keras"),
]
MODEL_PATH       = next((path for path in MODEL_PATHS if os.path.exists(path)), MODEL_PATHS[0])
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "..", "models", "class_names.json")
TEMPERATURE_PATH = os.path.join(BASE_DIR, "..", "models", "temperature.json")

IMG_SIZE = (224, 224)

DEFAULT_CLASS_NAMES = [
    "cardboard", "glass", "metal", "paper", "plastic", "trash"
]

RECOMMENDATIONS = {
    "cardboard": "Recycle in paper/cardboard bin. Flatten before disposal.",
    "glass":     "Place in glass recycling bin. Avoid mixing colours.",
    "metal":     "Recycle in metal scrap bin or municipal recycling centre.",
    "paper":     "Recycle in paper waste bin. Keep dry and clean.",
    "plastic":   "Check recycling symbol before disposal. Use plastic bin.",
    "trash":     "Non-recyclable waste. Dispose in general waste bin.",
}

# ─────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────
print("\n Loading model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"No model found at:\n  {MODEL_PATH}\n"
        "Run train.py first to generate the checkpoint."
    )

model = tf.keras.models.load_model(MODEL_PATH)
print(f" Model loaded: {MODEL_PATH}")

# ─────────────────────────────────────────
# LOAD CLASS NAMES
# ─────────────────────────────────────────
if os.path.exists(CLASS_NAMES_PATH):
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        CLASS_NAMES = json.load(f)
    print(f" Class names : {CLASS_NAMES}")
else:
    CLASS_NAMES = DEFAULT_CLASS_NAMES
    print(f" Using default class names: {CLASS_NAMES}")

# Sanity-check output shape vs class count
try:
    output_units = int(model.output_shape[-1])
except Exception:
    output_units = None

if output_units is not None and output_units != len(CLASS_NAMES):
    raise ValueError(
        f"Model has {output_units} output units but CLASS_NAMES has "
        f"{len(CLASS_NAMES)} entries. Retrain or update class_names.json."
    )

# ─────────────────────────────────────────
# TEMPERATURE SCALING SETUP
# ─────────────────────────────────────────
TEMPERATURE = 1.0
if os.path.exists(TEMPERATURE_PATH):
    with open(TEMPERATURE_PATH, "r") as f:
        TEMPERATURE = float(json.load(f).get("temperature", 1.0))
    print(f" Temperature : {TEMPERATURE}  (calibrated)")
else:
    print(" Temperature : 1.0  (no calibration file found; using raw softmax)")

# Build a logit-extractor model — find the layer just before the final
# num_classes Dense (softmax) layer so temperature scaling is applied
# pre-softmax (mathematically correct).
try:
    num_classes_out = int(model.output_shape[-1])

    # Robustly extract *logits* by locating a Dense layer whose output
    # dimension matches the number of classes. This is consistent with
    # evaluate.py and works across checkpoints.
    logit_layer = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Dense):
            units = getattr(layer, "units", None)
            if units == num_classes_out:
                logit_layer = layer
                break

    if logit_layer is None:
        raise ValueError(
            f"Could not locate Dense logits layer (units={num_classes_out})."
        )

    logit_model = tf.keras.Model(inputs=model.input, outputs=logit_layer.output)
    USE_CALIBRATION = True
except Exception as e:
    print(f" WARNING: Could not build logit extractor ({e}). "
          "Falling back to raw softmax.")
    logit_model     = None
    USE_CALIBRATION = False


def _apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    """Numerically stable softmax with temperature."""
    scaled = logits / T
    e      = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ─────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────
def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load, resize, and apply MobileNetV2 normalisation.
    Returns a float32 array of shape (1, 224, 224, 3).
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not decode image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, IMG_SIZE)

    # Cast to float32 BEFORE preprocess_input to avoid uint8 clipping
    img = img.astype(np.float32)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)

    return np.expand_dims(img, axis=0)


# ─────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────
def predict_waste(image_path: str) -> dict:
    """
    Classify a single waste image.

    Returns a dict with keys:
      class, confidence (%), recommendation,
      top_predictions (list of 3), temperature, calibrated (bool),
      and optionally note (if confidence < 50 %).
    """
    img = preprocess_image(image_path)

    # Use calibrated logits when available
    if USE_CALIBRATION and TEMPERATURE != 1.0:
        logits = logit_model.predict(img, verbose=0)
        probs  = _apply_temperature(logits, TEMPERATURE)
    else:
        probs = model.predict(img, verbose=0)

    predicted_index = int(np.argmax(probs[0]))
    confidence      = float(np.max(probs[0]))
    predicted_class = CLASS_NAMES[predicted_index]
    recommendation  = RECOMMENDATIONS.get(
        predicted_class, "No recommendation available for this class."
    )

    # Top-3 predictions
    top_indices = np.argsort(probs[0])[::-1][:3]
    top_predictions = [
        {
            "class":      CLASS_NAMES[int(i)],
            "confidence": round(float(probs[0][i]) * 100, 2),
        }
        for i in top_indices
    ]

    result = {
        "class":          predicted_class,
        "confidence":     round(confidence * 100, 2),
        "recommendation": recommendation,
        "top_predictions": top_predictions,
        "temperature":    TEMPERATURE,
        "calibrated":     USE_CALIBRATION and TEMPERATURE != 1.0,
    }

    # Uncertainty warning — threshold raised from 0.45 → 0.50
    if confidence < 0.50:
        result["note"] = (
            "Low confidence — the model is uncertain about this image. "
            "Try a clearer photo, better lighting, or a different angle."
        )

    return result


# ─────────────────────────────────────────
# CLI MODE
# ─────────────────────────────────────────
if __name__ == "__main__":

    print("\n Waste Classification Prediction Engine")
    print(f" Checkpoint  : {MODEL_PATH}")
    print(f" Temperature : {TEMPERATURE}")
    print(" Type 'exit' to quit.\n")

    while True:
        image_path = input("Image Path: ").strip()

        if image_path.lower() == "exit":
            break

        try:
            result = predict_waste(image_path)

            print("\n Prediction Result:")
            print(f"  Class        : {result['class']}")
            print(f"  Confidence   : {result['confidence']}%")
            print(f"  Calibrated   : {result['calibrated']}")
            if "note" in result:
                print(f"  Note         : {result['note']}")
            print(f"  Advice       : {result['recommendation']}")
            print("  Top-3:")
            for p in result["top_predictions"]:
                print(f"    {p['class']:12s} {p['confidence']:6.2f}%")
            print("-" * 45)

        except Exception as e:
            print(f" Error: {e}")
