"""
Dataset Preparation Script
Renames Kaggle folder names to match project label names.

Run from project root:
    python data/prepare_datasets.py
"""
import shutil
from pathlib import Path

RENAME_MAP = {
    # PlantVillage → project names
    "Tomato___Early_blight":               "Tomato Early Blight",
    "Tomato___Late_blight":                "Tomato Late Blight",
    "Tomato___Leaf_Mold":                  "Tomato Leaf Mold",
    "Tomato___healthy":                    "Healthy",
    "Potato___Late_blight":                "Potato Late Blight",
    "Potato___healthy":                    "Healthy",
    "Corn_(maize)___Northern_Leaf_Blight": "Maize Northern Leaf Blight",
    "Corn_(maize)___Gray_leaf_spot":       "Maize Gray Leaf Spot",
    "Corn_(maize)___healthy":              "Healthy",
    "Wheat___Yellow_Rust_Stripe_Rust":     "Wheat Rust (Stem Rust)",
    "Wheat___Powdery_mildew":              "Wheat Powdery Mildew",
    "Wheat___Loose_Smut":                  "Wheat Loose Smut",
    "Wheat___healthy":                     "Healthy",
    # Rice dataset
    "Rice___Blast":                        "Rice Blast",
    "Rice___Brown_Spot":                   "Rice Brown Spot",
    "Rice___Bacterial_blight":             "Rice Bacterial Blight",
    "Rice___Healthy":                      "Healthy",
    # Cotton dataset
    "diseased":                            "Cotton Bollworm",
    "fresh":                               "Healthy",
    # Soybean
    "Soybean___healthy":                   "Healthy",
    "Soybean___Rust":                      "Soybean Rust",
}

dataset_dir = Path("data/raw/disease_dataset")
dataset_dir.mkdir(parents=True, exist_ok=True)

print("Processing disease dataset folders...\n")
for old_name, new_name in RENAME_MAP.items():
    old_path = dataset_dir / old_name
    new_path = dataset_dir / new_name
    if not old_path.exists():
        continue
    if new_path.exists():
        # Merge into existing folder
        count = 0
        for img in old_path.iterdir():
            dest = new_path / img.name
            if dest.exists():
                dest = new_path / f"{old_name}_{img.name}"
            shutil.copy(str(img), str(dest))
            count += 1
        shutil.rmtree(old_path)
        print(f"  Merged  {old_name} → {new_name}  ({count} files)")
    else:
        old_path.rename(new_path)
        print(f"  Renamed {old_name} → {new_name}")

print("\nFinal folders in disease_dataset:")
for f in sorted(dataset_dir.iterdir()):
    if f.is_dir():
        count = len(list(f.glob("*")))
        print(f"  {f.name:<40} {count:>5} images")

print("\n[Done] Now run: python ml/training/train_models.py --task both")