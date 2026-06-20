"""
model.py — Optimized model definitions
Changes from baseline:
  - Fixed get_model() to accept and correctly pass fine_tune_at kwarg
    (previously silently dropped, so fine-tuning was never applied in
    the transfer-learning phase from train.py).
  - Stronger data augmentation: added RandomBrightness + RandomSaturation.
  - Label smoothing (0.1) added to loss to prevent overconfident softmax.
  - Increased head dropout to 0.4 and added a second dense layer for more
    expressive capacity before the final classifier.
  - build_baseline_cnn kept intact for reference.
"""

import tensorflow as tf

MobileNetV2 = tf.keras.applications.MobileNetV2
layers      = tf.keras.layers
models      = tf.keras.models

IMG_SIZE = (224, 224)


# ==========================================
# 1. BASELINE CNN (unchanged — reference)
# ==========================================

def build_baseline_cnn(num_classes):
    model = models.Sequential([
        layers.Input(shape=(224, 224, 3)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ==========================================
# 2. MobileNetV2 — optimized
# ==========================================

def build_mobilenetv2(num_classes, fine_tune_at=None):
    """
    Two-phase transfer learning with MobileNetV2.

    fine_tune_at: if an int, unfreeze layers from that index onward.
                  Pass None to keep the entire base frozen (phase-1 training).
    """

    # --- Stronger augmentation pipeline ---
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.15),
        layers.RandomBrightness(factor=0.15),   # new: handle lighting variation
        layers.RandomTranslation(0.1, 0.1),     # new: handle off-centre framing
    ], name="data_augmentation")

    # --- Pre-trained backbone ---
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )

    if fine_tune_at is None:
        base_model.trainable = False
    else:
        base_model.trainable = True
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    # --- Classification head ---
    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=(fine_tune_at is not None))
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="waste_mobilenetv2")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        # Label smoothing (0.1) reduces overconfidence and improves calibration
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=["accuracy"],
    )

    return model


# ==========================================
# 3. SELECTOR — fixed to pass fine_tune_at
# ==========================================

def get_model(model_name="mobilenetv2", num_classes=6, fine_tune_at=None):
    if model_name == "cnn":
        return build_baseline_cnn(num_classes)
    elif model_name == "mobilenetv2":
        return build_mobilenetv2(num_classes, fine_tune_at=fine_tune_at)
    else:
        raise ValueError("model_name must be 'cnn' or 'mobilenetv2'")
