"""
CNN Model Architectures
Crop Classifier  — MobileNetV2
Disease Detector — EfficientNetB0
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import IMAGE_SIZE, NUM_CROP_CLASSES, NUM_DISEASE_CLASSES


def build_crop_classifier():
    """MobileNetV2 + custom classification head for crop type ID."""
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.optimizers import Adam

    base = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(NUM_CROP_CLASSES, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"[CropClassifier] Built — {model.count_params():,} params")
    return model


def build_disease_detector():
    """EfficientNetB0 + custom head for disease detection."""
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import EfficientNetB0
    from tensorflow.keras.optimizers import Adam

    base = EfficientNetB0(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False

    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    output = layers.Dense(NUM_DISEASE_CLASSES, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    print(f"[DiseaseDetector] Built — {model.count_params():,} params")
    return model


def unfreeze_and_fine_tune(model, num_layers: int = 20, new_lr: float = 1e-5):
    """Unfreeze top N base layers for fine-tuning."""
    from tensorflow.keras.optimizers import Adam
    for layer in model.layers[-num_layers:]:
        layer.trainable = True
    model.compile(
        optimizer=Adam(learning_rate=new_lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    trainable = sum(1 for l in model.layers if l.trainable)
    print(f"[FineTune] {trainable} trainable layers | LR={new_lr}")
    return model