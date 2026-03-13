"""
=============================================================
  CropSense AI — Master Dataset Preparation Script
  Automatically prepares ALL crop and disease datasets

  What it does:
    ✅ Copies 50 images per class from your downloaded datasets
    ✅ Resizes all images to 224x224 (model-ready)
    ✅ Renames Kaggle folders to match project label names
    ✅ Merges "Healthy" images from multiple sources
    ✅ Prepares both crop_dataset and disease_dataset
    ✅ Prints a full summary report at the end

  Usage:
    1. Edit the SOURCE PATHS section below
    2. Run: python scripts/prepare_all_datasets.py
=============================================================
"""

import os
import shutil
import random
import cv2
import numpy as np
from pathlib import Path

# ─────────────────────────────────────────────────────────────
#  ✏️  EDIT THESE PATHS to match your downloaded dataset locations
# ─────────────────────────────────────────────────────────────

SOURCE_PATHS = {
    # After extracting zip, path should be:
    "rice": r"C:\Users\KIIT0001\Downloads\Rice_Image_Dataset",
    # ↑ This is the folder containing Arborio, Basmati, Ipsala, Jasmine, Karacadag

    "wheat":         r"C:\Users\KIIT0001\Downloads\Wheat_Dataset",
    "maize":         r"C:\Users\KIIT0001\Downloads\Maize_Dataset",
    "tomato":        r"C:\Users\KIIT0001\Downloads\Tomato_Dataset",
    "potato":        r"C:\Users\KIIT0001\Downloads\Potato_Dataset",
    "cotton":        r"C:\Users\KIIT0001\Downloads\Cotton_Dataset",
    "soybean":       r"C:\Users\KIIT0001\Downloads\Soybean_Dataset",
    "plantvillage":  r"C:\Users\KIIT0001\Downloads\PlantVillage",
    "rice_disease":  r"C:\Users\KIIT0001\Downloads\Rice_Disease_Dataset",
    "wheat_disease": r"C:\Users\KIIT0001\Downloads\Wheat_Disease_Dataset",
}

# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
CROP_DEST      = PROJECT_ROOT / "data" / "raw" / "crop_dataset"
DISEASE_DEST   = PROJECT_ROOT / "data" / "raw" / "disease_dataset"
IMAGES_PER_CLASS = 50
TARGET_SIZE      = (224, 224)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ─────────────────────────────────────────────────────────────
#  PlantVillage folder → project disease label mapping
# ─────────────────────────────────────────────────────────────

PLANTVILLAGE_MAP = {
    "Tomato___Early_blight":                    "Tomato Early Blight",
    "Tomato___Late_blight":                     "Tomato Late Blight",
    "Tomato___Leaf_Mold":                       "Tomato Leaf Mold",
    "Tomato___healthy":                         "Healthy",
    "Potato___Late_blight":                     "Potato Late Blight",
    "Potato___healthy":                         "Healthy",
    "Corn_(maize)___Northern_Leaf_Blight":      "Maize Northern Leaf Blight",
    "Corn_(maize)___Gray_leaf_spot":            "Maize Gray Leaf Spot",
    "Corn_(maize)___healthy":                   "Healthy",
    "Wheat___Yellow_Rust_Stripe_Rust":          "Wheat Rust (Stem Rust)",
    "Wheat___Powdery_mildew":                   "Wheat Powdery Mildew",
    "Wheat___healthy":                          "Healthy",
    "Tomato___Bacterial_spot":                  "Tomato Early Blight",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato Leaf Mold",
}

RICE_DISEASE_MAP = {
    "Blast":             "Rice Blast",
    "Brown Spot":        "Rice Brown Spot",
    "Bacterial Blight":  "Rice Bacterial Blight",
    "Healthy":           "Healthy",
    "blast":             "Rice Blast",
    "brown_spot":        "Rice Brown Spot",
    "bacterial_blight":  "Rice Bacterial Blight",
    "healthy":           "Healthy",
}

WHEAT_DISEASE_MAP = {
    "Stem_Rust":         "Wheat Rust (Stem Rust)",
    "Powdery_Mildew":    "Wheat Powdery Mildew",
    "Loose_Smut":        "Wheat Loose Smut",
    "Healthy":           "Healthy",
    "stem rust":         "Wheat Rust (Stem Rust)",
    "powdery mildew":    "Wheat Powdery Mildew",
    "loose smut":        "Wheat Loose Smut",
    "healthy":           "Healthy",
}

# ─────────────────────────────────────────────────────────────
#  CORE UTILITIES
# ─────────────────────────────────────────────────────────────

def collect_images(folder: Path) -> list:
    """Recursively collect all image file paths from a folder."""
    images = []
    if not folder.exists():
        return images
    for ext in IMAGE_EXTENSIONS:
        images.extend(folder.rglob(f"*{ext}"))
        images.extend(folder.rglob(f"*{ext.upper()}"))
    return images


def copy_and_resize(src: Path, dst: Path):
    """Copy an image to destination, resizing to 224x224."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = cv2.imread(str(src))
        if img is None:
            shutil.copy(str(src), str(dst))
            return
        img_resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img_resized)
    except Exception:
        shutil.copy(str(src), str(dst))


def copy_n_images(source_folder: Path, dest_folder: Path,
                  n: int = IMAGES_PER_CLASS, label: str = "") -> int:
    """
    Copy n random images from source_folder to dest_folder.
    Resizes each image to 224x224.
    Returns number of images actually copied.
    """
    images = collect_images(source_folder)
    if not images:
        print(f"    [WARN] No images found in: {source_folder}")
        return 0

    selected = random.sample(images, min(n, len(images)))
    dest_folder.mkdir(parents=True, exist_ok=True)

    copied = 0
    for i, img_path in enumerate(selected):
        dst = dest_folder / f"{label.replace(' ','_').replace('/','_')}_{i+1:04d}{img_path.suffix.lower()}"
        copy_and_resize(img_path, dst)
        copied += 1

    return copied


def print_header(title: str):
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)


def source_exists(key: str) -> bool:
    path = Path(SOURCE_PATHS.get(key, ""))
    if not path.exists():
        print(f"  [SKIP] '{key}' path not found: {path}")
        print(f"         Set the correct path in SOURCE_PATHS dict above.")
        return False
    return True


# ─────────────────────────────────────────────────────────────
#  CROP DATASET PREPARATION
# ─────────────────────────────────────────────────────────────

def prepare_rice():
    """
    Rice dataset has sub-variety folders:
    Rice_Image_Dataset/
        Arborio/
        Basmati/
        Ipsala/
        Jasmine/
        Karacadag/
    We keep the sub-variety structure.
    """
    print_header("RICE — Crop Dataset")
    if not source_exists("rice"):
        return 0

    src  = Path(SOURCE_PATHS["rice"])
    dest = CROP_DEST / "Rice"
    total = 0

    varieties = [d for d in src.iterdir() if d.is_dir()]
    if not varieties:
        # Flat folder — copy directly
        copied = copy_n_images(src, dest, IMAGES_PER_CLASS, "rice")
        print(f"  Rice (flat)  →  {copied} images")
        return copied

    for variety in varieties:
        copied = copy_n_images(
            variety,
            dest / variety.name,
            IMAGES_PER_CLASS,
            variety.name
        )
        print(f"  Rice/{variety.name:<20}  →  {copied} images")
        total += copied

    return total


def prepare_single_crop(key: str, label: str) -> int:
    """
    Prepare a flat crop dataset (Wheat, Tomato, Potato, Cotton, Soybean).
    Looks for images directly or in sub-folders.
    """
    print_header(f"{label.upper()} — Crop Dataset")
    if not source_exists(key):
        return 0

    src  = Path(SOURCE_PATHS[key])
    dest = CROP_DEST / label

    # Check if it has sub-folders
    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []

    if sub_dirs:
        total = 0
        for sub in sub_dirs:
            copied = copy_n_images(sub, dest / sub.name, IMAGES_PER_CLASS, sub.name)
            print(f"  {label}/{sub.name:<25}  →  {copied} images")
            total += copied
        return total
    else:
        copied = copy_n_images(src, dest, IMAGES_PER_CLASS, label.lower())
        print(f"  {label:<30}  →  {copied} images")
        return copied


def prepare_maize_crop() -> int:
    """Maize dataset from Kaggle has disease sub-folders; use all for crop ID."""
    print_header("MAIZE — Crop Dataset")
    if not source_exists("maize"):
        return 0

    src  = Path(SOURCE_PATHS["maize"])
    dest = CROP_DEST / "Maize"
    total = 0

    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []
    if sub_dirs:
        for sub in sub_dirs:
            copied = copy_n_images(sub, dest / sub.name, IMAGES_PER_CLASS, sub.name)
            print(f"  Maize/{sub.name:<25}  →  {copied} images")
            total += copied
    else:
        total = copy_n_images(src, dest, IMAGES_PER_CLASS, "maize")
        print(f"  Maize  →  {total} images")

    return total


# ─────────────────────────────────────────────────────────────
#  DISEASE DATASET PREPARATION
# ─────────────────────────────────────────────────────────────

def prepare_plantvillage() -> dict:
    """
    PlantVillage is the main disease dataset.
    Maps Kaggle folder names → project disease label names.
    Returns dict of {label: count} for summary.
    """
    print_header("PLANTVILLAGE — Disease Dataset")
    if not source_exists("plantvillage"):
        return {}

    src     = Path(SOURCE_PATHS["plantvillage"])
    results = {}

    # PlantVillage may have a nested structure
    # Try to find the actual class folders
    candidate_root = src
    sub_dirs = [d for d in src.iterdir() if d.is_dir()]

    # If there's only one sub-folder (e.g. "PlantVillage/"), go deeper
    if len(sub_dirs) == 1:
        candidate_root = sub_dirs[0]
        sub_dirs = [d for d in candidate_root.iterdir() if d.is_dir()]

    matched = 0
    for folder in sub_dirs:
        folder_name = folder.name

        # Find matching label
        label = None
        for kaggle_name, proj_label in PLANTVILLAGE_MAP.items():
            if kaggle_name.lower() in folder_name.lower() or \
               folder_name.lower() in kaggle_name.lower():
                label = proj_label
                break

        if label is None:
            # Try partial match
            for kaggle_name, proj_label in PLANTVILLAGE_MAP.items():
                parts = kaggle_name.replace("___", "_").replace("(", "").replace(")", "").split("_")
                if any(p.lower() in folder_name.lower() for p in parts if len(p) > 3):
                    label = proj_label
                    break

        if label:
            dest   = DISEASE_DEST / label
            copied = copy_n_images(folder, dest, IMAGES_PER_CLASS, label)
            results[label] = results.get(label, 0) + copied
            print(f"  {folder_name:<45}  →  {label}  ({copied} imgs)")
            matched += 1
        else:
            print(f"  [SKIP] No mapping for: {folder_name}")

    print(f"\n  Matched {matched} folders from PlantVillage")
    return results


def prepare_rice_diseases() -> dict:
    """Rice-specific disease images."""
    print_header("RICE DISEASES — Disease Dataset")
    if not source_exists("rice_disease"):
        return {}

    src     = Path(SOURCE_PATHS["rice_disease"])
    results = {}

    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []

    if not sub_dirs:
        print(f"  [WARN] No sub-folders found in rice disease path")
        return {}

    for folder in sub_dirs:
        label = None
        for map_key, proj_label in RICE_DISEASE_MAP.items():
            if map_key.lower() in folder.name.lower() or \
               folder.name.lower() in map_key.lower():
                label = proj_label
                break

        if label:
            dest   = DISEASE_DEST / label
            copied = copy_n_images(folder, dest, IMAGES_PER_CLASS, label)
            results[label] = results.get(label, 0) + copied
            print(f"  {folder.name:<35}  →  {label}  ({copied} imgs)")
        else:
            print(f"  [SKIP] {folder.name}")

    return results


def prepare_wheat_diseases() -> dict:
    """Wheat-specific disease images."""
    print_header("WHEAT DISEASES — Disease Dataset")
    if not source_exists("wheat_disease"):
        return {}

    src     = Path(SOURCE_PATHS["wheat_disease"])
    results = {}

    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []

    for folder in sub_dirs:
        label = None
        for map_key, proj_label in WHEAT_DISEASE_MAP.items():
            if map_key.lower() in folder.name.lower() or \
               folder.name.lower() in map_key.lower():
                label = proj_label
                break

        if label:
            dest   = DISEASE_DEST / label
            copied = copy_n_images(folder, dest, IMAGES_PER_CLASS, label)
            results[label] = results.get(label, 0) + copied
            print(f"  {folder.name:<35}  →  {label}  ({copied} imgs)")
        else:
            print(f"  [SKIP] {folder.name}")

    return results


def prepare_cotton_disease() -> dict:
    """Cotton bollworm/disease images."""
    print_header("COTTON DISEASE — Disease Dataset")
    if not source_exists("cotton"):
        return {}

    src  = Path(SOURCE_PATHS["cotton"])
    results = {}

    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []

    if sub_dirs:
        for folder in sub_dirs:
            name_lower = folder.name.lower()
            if any(x in name_lower for x in ["disease", "bollworm", "infected", "diseased", "unhealthy"]):
                label  = "Cotton Bollworm"
            elif any(x in name_lower for x in ["healthy", "fresh", "normal", "good"]):
                label  = "Healthy"
            else:
                label  = "Cotton Bollworm"

            dest   = DISEASE_DEST / label
            copied = copy_n_images(folder, dest, IMAGES_PER_CLASS, label)
            results[label] = results.get(label, 0) + copied
            print(f"  {folder.name:<35}  →  {label}  ({copied} imgs)")
    else:
        dest   = DISEASE_DEST / "Cotton Bollworm"
        copied = copy_n_images(src, dest, IMAGES_PER_CLASS, "Cotton Bollworm")
        results["Cotton Bollworm"] = copied
        print(f"  Cotton (flat)  →  Cotton Bollworm  ({copied} imgs)")

    return results


def prepare_soybean_disease() -> dict:
    """Soybean rust images."""
    print_header("SOYBEAN DISEASE — Disease Dataset")
    if not source_exists("soybean"):
        return {}

    src     = Path(SOURCE_PATHS["soybean"])
    results = {}

    sub_dirs = [d for d in src.iterdir() if d.is_dir()] if src.exists() else []

    if sub_dirs:
        for folder in sub_dirs:
            name_lower = folder.name.lower()
            if any(x in name_lower for x in ["rust", "disease", "infected"]):
                label = "Soybean Rust"
            else:
                label = "Healthy"

            dest   = DISEASE_DEST / label
            copied = copy_n_images(folder, dest, IMAGES_PER_CLASS, label)
            results[label] = results.get(label, 0) + copied
            print(f"  {folder.name:<35}  →  {label}  ({copied} imgs)")
    else:
        dest   = DISEASE_DEST / "Soybean Rust"
        copied = copy_n_images(src, dest, IMAGES_PER_CLASS, "Soybean Rust")
        results["Soybean Rust"] = copied
        print(f"  Soybean (flat)  →  Soybean Rust  ({copied} imgs)")

    return results


# ─────────────────────────────────────────────────────────────
#  SUMMARY REPORT
# ─────────────────────────────────────────────────────────────

def print_summary():
    """Print final count of all images prepared."""
    print("\n" + "="*60)
    print("  FINAL DATASET SUMMARY")
    print("="*60)

    print("\n  📁 CROP DATASET")
    print(f"  {'Folder':<35} {'Images':>8}")
    print("  " + "-"*45)
    total_crop = 0
    if CROP_DEST.exists():
        for crop_dir in sorted(CROP_DEST.iterdir()):
            if crop_dir.is_dir():
                # Count recursively
                count = len(list(crop_dir.rglob("*.jpg"))) + \
                        len(list(crop_dir.rglob("*.png"))) + \
                        len(list(crop_dir.rglob("*.jpeg")))
                print(f"  {str(crop_dir.relative_to(CROP_DEST)):<35} {count:>8}")
                total_crop += count
    print(f"  {'TOTAL':<35} {total_crop:>8}")

    print("\n  🦠 DISEASE DATASET")
    print(f"  {'Folder':<35} {'Images':>8}")
    print("  " + "-"*45)
    total_disease = 0
    if DISEASE_DEST.exists():
        for dis_dir in sorted(DISEASE_DEST.iterdir()):
            if dis_dir.is_dir():
                count = len(list(dis_dir.rglob("*.jpg"))) + \
                        len(list(dis_dir.rglob("*.png"))) + \
                        len(list(dis_dir.rglob("*.jpeg")))
                print(f"  {dis_dir.name:<35} {count:>8}")
                total_disease += count
    print(f"  {'TOTAL':<35} {total_disease:>8}")

    print("\n" + "="*60)
    print(f"  Grand Total: {total_crop + total_disease} images prepared")
    print("="*60)

    print("\n  ✅ Next Steps:")
    print("     python ml/training/train_models.py --task both")
    print("     python run.py")
    print()


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("\n" + "="*60)
    print("  🌾 CropSense AI — Master Dataset Preparation")
    print(f"  Images per class : {IMAGES_PER_CLASS}")
    print(f"  Target size      : {TARGET_SIZE[0]}×{TARGET_SIZE[1]} px")
    print(f"  Crop dest        : {CROP_DEST}")
    print(f"  Disease dest     : {DISEASE_DEST}")
    print("="*60)

    # Create base directories
    CROP_DEST.mkdir(parents=True, exist_ok=True)
    DISEASE_DEST.mkdir(parents=True, exist_ok=True)

    random.seed(42)   # reproducible sampling

    # ── Crop datasets ──────────────────────────────────────
    prepare_rice()
    prepare_single_crop("wheat",   "Wheat")
    prepare_maize_crop()
    prepare_single_crop("tomato",  "Tomato")
    prepare_single_crop("potato",  "Potato")
    prepare_single_crop("cotton",  "Cotton")
    prepare_single_crop("soybean", "Soybean")

    # ── Disease datasets ───────────────────────────────────
    prepare_plantvillage()
    prepare_rice_diseases()
    prepare_wheat_diseases()
    prepare_cotton_disease()
    prepare_soybean_disease()

    # ── Final summary ──────────────────────────────────────
    print_summary()