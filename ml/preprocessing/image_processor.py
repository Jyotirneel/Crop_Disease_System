"""
Image Preprocessing Pipeline
Load → resize → normalize → quality analysis → augmentation
"""
import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config.settings import IMAGE_SIZE


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Ensure it is a valid JPG/PNG.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_image_from_path(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_image(img: np.ndarray, size: tuple = IMAGE_SIZE) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def normalize_image(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) / 255.0


def preprocess_for_model(image_bytes: bytes) -> np.ndarray:
    """Full pipeline: bytes → (1, 224, 224, 3) float32 tensor."""
    img = load_image_from_bytes(image_bytes)
    img = resize_image(img, IMAGE_SIZE)
    img = normalize_image(img)
    return np.expand_dims(img, axis=0)


def assess_image_quality(image_bytes: bytes) -> dict:
    """
    Analyse visual quality using OpenCV color + texture analysis.
    Returns: quality label, score, and metrics.
    """
    img = load_image_from_bytes(image_bytes)
    img = resize_image(img, (224, 224))

    # Green channel ratio (healthy plant proxy)
    r, g, b     = img[:,:,0], img[:,:,1], img[:,:,2]
    green_ratio = float(np.mean(g)) / (
        float(np.mean(r)) + float(np.mean(g)) + float(np.mean(b)) + 1e-6
    )

    # Discoloration detection
    hsv          = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    yellow_mask  = cv2.inRange(hsv, np.array([20,100,100]), np.array([30,255,255]))
    brown_mask   = cv2.inRange(hsv, np.array([10,50,50]),   np.array([20,255,200]))
    yellow_ratio = np.sum(yellow_mask > 0) / (224 * 224)
    brown_ratio  = np.sum(brown_mask  > 0) / (224 * 224)

    # Texture sharpness
    gray    = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Score
    score  = 100
    score -= (yellow_ratio + brown_ratio) * 200
    score -= max(0, (0.30 - green_ratio) * 150)
    score  = max(0, min(100, score))

    if score >= 65:
        quality     = "Healthy"
        explanation = "Leaf color and texture appear normal with minimal damage."
    elif score >= 35:
        quality     = "Moderate"
        explanation = "Partial discoloration or minor spots detected. Monitor closely."
    else:
        quality     = "Poor"
        explanation = "Significant yellowing, browning, or texture irregularities detected."

    return {
        "quality":       quality,
        "quality_score": round(score, 1),
        "explanation":   explanation,
        "metrics": {
            "green_ratio":       round(green_ratio, 3),
            "yellow_area_pct":   round(yellow_ratio * 100, 2),
            "brown_area_pct":    round(brown_ratio  * 100, 2),
            "texture_variance":  round(lap_var, 2)
        }
    }


def augment_image(img: np.ndarray) -> list:
    """Generate augmented versions for training."""
    return [
        img,
        cv2.flip(img, 1),
        cv2.flip(img, 0),
        cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        np.clip(img * 1.3, 0, 255).astype(np.uint8),
        np.clip(img * 0.7, 0, 255).astype(np.uint8),
        cv2.GaussianBlur(img, (5, 5), 0)
    ]


def load_dataset_from_directory(data_dir: str, label_map: dict) -> tuple:
    """
    Load images from directory structure:
        data_dir/ClassName/img.jpg ...

    Returns (X, y) numpy arrays ready for training.
    """
    X, y      = [], []
    data_path = Path(data_dir)

    print(f"[DataLoader] Scanning: {data_path}")
    for class_name, label_idx in label_map.items():
        class_dir = data_path / class_name
        if not class_dir.exists():
            print(f"  [WARN] Missing: {class_dir}")
            continue

        images = (list(class_dir.glob("*.jpg")) +
                  list(class_dir.glob("*.jpeg")) +
                  list(class_dir.glob("*.png")))

        print(f"  [{class_name}] {len(images)} images")
        for img_path in images:
            try:
                img = load_image_from_path(str(img_path))
                img = resize_image(img, IMAGE_SIZE)
                img = normalize_image(img)
                X.append(img)
                y.append(label_idx)
            except Exception as e:
                print(f"    [SKIP] {img_path.name}: {e}")

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)