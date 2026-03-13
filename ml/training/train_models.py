"""
Model Training Script — handles flat AND nested folder structures

Usage:
    python ml/training/train_models.py --task both
    python ml/training/train_models.py --task crop
    python ml/training/train_models.py --task disease
"""
import sys, argparse
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from config.settings import BATCH_SIZE, EPOCHS, CROP_MODEL_PATH, DISEASE_MODEL_PATH
from data.datasets.crop_knowledge_base import CROP_LABELS, DISEASE_LABELS
from ml.models.cnn_architecture import (
    build_crop_classifier, build_disease_detector, unfreeze_and_fine_tune
)

IMAGE_SIZE       = (224, 224)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


# ─── Image Loading ────────────────────────────────────────

def load_images_from_folder(folder: Path, label_idx: int,
                             X: list, y: list, label_name: str):
    """
    Load images from a folder.
    Handles BOTH flat and nested (sub-folder) structures.

    Flat:   folder/img001.jpg
    Nested: folder/SubClass/img001.jpg
    """
    import cv2

    # Collect all images recursively
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(folder.rglob(f"*{ext}"))
        images.extend(folder.rglob(f"*{ext.upper()}"))

    if not images:
        print(f"    [WARN] No images in: {folder}")
        return

    print(f"    {label_name:<35} {len(images):>5} images found")

    for img_path in images:
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            img = img.astype(np.float32) / 255.0
            X.append(img)
            y.append(label_idx)
        except Exception as e:
            print(f"      [SKIP] {img_path.name}: {e}")


def load_dataset(data_dir: str, label_list: list) -> tuple:
    """
    Load full dataset from directory.
    Matches folder names to label_list (case-insensitive).
    Handles sub-folders inside each class folder.

    Returns (X, y) numpy arrays.
    """
    X, y      = [], []
    data_path = Path(data_dir)

    print(f"\n  Scanning: {data_path}")

    if not data_path.exists():
        print(f"  [ERROR] Path not found: {data_path}")
        return np.array([]), np.array([])

    # Get all top-level folders
    class_folders = [d for d in data_path.iterdir() if d.is_dir()]

    for class_folder in sorted(class_folders):
        folder_name = class_folder.name

        # Match folder name to label list (case-insensitive)
        label_idx = None
        label_name = None

        for idx, label in enumerate(label_list):
            if label.lower() == folder_name.lower():
                label_idx  = idx
                label_name = label
                break

        # Try partial match if exact match fails
        if label_idx is None:
            for idx, label in enumerate(label_list):
                if (label.lower() in folder_name.lower() or
                        folder_name.lower() in label.lower()):
                    label_idx  = idx
                    label_name = label
                    break

        if label_idx is not None:
            load_images_from_folder(class_folder, label_idx,
                                    X, y, label_name)
        else:
            print(f"    [SKIP] '{folder_name}' not in label list")

    if not X:
        return np.array([]), np.array([])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


# ─── Callbacks ────────────────────────────────────────────

def get_callbacks(name: str):
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )
    return [
        EarlyStopping(
            monitor="val_loss", patience=7,
            restore_best_weights=True, verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.3,
            patience=3, min_lr=1e-7, verbose=1
        ),
        ModelCheckpoint(
            str(PROJECT_ROOT / "ml" / "models" / f"{name}_best.h5"),
            monitor="val_accuracy",
            save_best_only=True, verbose=1
        )
    ]


# ─── Train Crop Classifier ────────────────────────────────

def train_crop_classifier(data_dir: str):
    print("\n" + "="*55)
    print("  TRAINING: Crop Type Classifier")
    print("="*55)

    try:
        from sklearn.model_selection import train_test_split

        print("\n[1/4] Loading crop dataset...")
        X, y = load_dataset(data_dir, CROP_LABELS)

        if len(X) == 0:
            print("[ERROR] No images loaded. Check your crop_dataset path.")
            print(f"        Expected: {data_dir}")
            return

        # Class distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"\n  Total images : {len(X)}")
        print(f"  Classes      : {len(unique)}")
        print("  Distribution :")
        for idx, cnt in zip(unique, counts):
            print(f"    [{idx}] {CROP_LABELS[idx]:<20} {cnt} images")

        # Train/val split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\n  Train: {len(X_train)} | Val: {len(X_val)}")

        # Build model
        print("\n[2/4] Building MobileNetV2 model...")
        model = build_crop_classifier()

        # Phase 1: Head only
        print("\n[3/4] Phase 1 — Training classification head...")
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS // 2,
            callbacks=get_callbacks("crop_classifier"),
            verbose=1
        )

        # Phase 2: Fine-tune
        print("\n[4/4] Phase 2 — Fine-tuning top layers...")
        model = unfreeze_and_fine_tune(model, num_layers=20)
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=max(8, BATCH_SIZE // 2),
            epochs=EPOCHS // 2,
            callbacks=get_callbacks("crop_classifier_ft"),
            verbose=1
        )

        # Save
        model.save(CROP_MODEL_PATH)
        _, acc = model.evaluate(X_val, y_val, verbose=0)
        print(f"\n[✓] Saved  → {CROP_MODEL_PATH}")
        print(f"[✓] Val Accuracy: {acc*100:.2f}%")

    except ImportError as e:
        print(f"[ERROR] Missing package: {e}")
        print("Run: pip install tensorflow scikit-learn")


# ─── Train Disease Detector ───────────────────────────────

def train_disease_detector(data_dir: str):
    print("\n" + "="*55)
    print("  TRAINING: Disease Detector")
    print("="*55)

    try:
        from sklearn.model_selection import train_test_split

        print("\n[1/4] Loading disease dataset...")
        X, y = load_dataset(data_dir, DISEASE_LABELS)

        if len(X) == 0:
            print("[ERROR] No images loaded. Check your disease_dataset path.")
            print(f"        Expected: {data_dir}")
            return

        # Class distribution
        unique, counts = np.unique(y, return_counts=True)
        print(f"\n  Total images : {len(X)}")
        print(f"  Classes      : {len(unique)}")
        print("  Distribution :")
        for idx, cnt in zip(unique, counts):
            print(f"    [{idx}] {DISEASE_LABELS[idx]:<35} {cnt} images")

        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\n  Train: {len(X_train)} | Val: {len(X_val)}")

        # Build model
        print("\n[2/4] Building EfficientNetB0 model...")
        model = build_disease_detector()

        # Phase 1
        print("\n[3/4] Phase 1 — Training classification head...")
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=BATCH_SIZE,
            epochs=EPOCHS // 2,
            callbacks=get_callbacks("disease_detector"),
            verbose=1
        )

        # Phase 2
        print("\n[4/4] Phase 2 — Fine-tuning top layers...")
        model = unfreeze_and_fine_tune(model, num_layers=30)
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            batch_size=max(8, BATCH_SIZE // 2),
            epochs=EPOCHS // 2,
            callbacks=get_callbacks("disease_detector_ft"),
            verbose=1
        )

        # Save
        model.save(DISEASE_MODEL_PATH)
        _, acc = model.evaluate(X_val, y_val, verbose=0)
        print(f"\n[✓] Saved  → {DISEASE_MODEL_PATH}")
        print(f"[✓] Val Accuracy: {acc*100:.2f}%")

    except ImportError as e:
        print(f"[ERROR] Missing package: {e}")
        print("Run: pip install tensorflow scikit-learn")


# ─── Entry Point ──────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CropSense AI models"
    )
    parser.add_argument(
        "--task",
        choices=["crop", "disease", "both"],
        default="both",
        help="Which model to train"
    )
    parser.add_argument(
        "--crop-data",
        default=str(PROJECT_ROOT / "data" / "raw" / "crop_dataset"),
        help="Path to crop classification dataset"
    )
    parser.add_argument(
        "--disease-data",
        default=str(PROJECT_ROOT / "data" / "raw" / "disease_dataset"),
        help="Path to disease detection dataset"
    )
    args = parser.parse_args()

    if args.task in ("crop",    "both"):
        train_crop_classifier(args.crop_data)

    if args.task in ("disease", "both"):
        train_disease_detector(args.disease_data)

    print("\n" + "="*55)
    print("  [DONE] Training complete!")
    print("  Run: python run.py")
    print("="*55 + "\n")