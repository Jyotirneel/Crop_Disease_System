"""
=============================================================
  Rice Dataset Copier — reads from EXTRACTED folder only
  Run AFTER extracting the zip file.

  Run: python scripts/copy_rice_subset.py
=============================================================
"""

import os
import shutil
import random
import cv2
from pathlib import Path

# ── PASTE YOUR EXTRACTED PATH HERE ─────────────────────────
# After running Expand-Archive, try this path:
SOURCE_DIR = r"C:\Users\KIIT0001\Downloads\Rice_Image_Dataset"

# If above fails, try:
# SOURCE_DIR = r"C:\Users\KIIT0001\Downloads\Rice_Image_Dataset\Rice_Image_Dataset"

# ── Project destination ─────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEST_DIR     = PROJECT_ROOT / "data" / "raw" / "crop_dataset" / "Rice"

IMAGES_PER_VARIETY = 50
TARGET_SIZE        = (224, 224)
IMAGE_EXTENSIONS   = (".jpg", ".jpeg", ".png", ".bmp")
RICE_VARIETIES     = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]

random.seed(42)


def auto_find_rice_root(base_path: Path) -> Path:
    """
    Auto-detect the correct root folder that contains
    Arborio, Basmati, Ipsala, Jasmine, Karacadag sub-folders.
    """
    # Check base path directly
    sub_dirs = [d.name.lower() for d in base_path.iterdir() if d.is_dir()] \
               if base_path.exists() else []
    varieties_lower = [v.lower() for v in RICE_VARIETIES]
    matches = sum(1 for v in varieties_lower if v in sub_dirs)

    if matches >= 3:
        return base_path   # ← correct level

    # Go one level deeper
    if base_path.exists():
        for sub in base_path.iterdir():
            if sub.is_dir():
                sub_subs = [d.name.lower() for d in sub.iterdir() if d.is_dir()]
                matches = sum(1 for v in varieties_lower if v in sub_subs)
                if matches >= 3:
                    print(f"  [AUTO] Found rice root one level deeper: {sub}")
                    return sub

    return base_path   # fallback


def copy_and_resize(src: Path, dst: Path):
    """Resize image to 224x224 and copy to destination."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = cv2.imread(str(src))
        if img is None:
            shutil.copy(str(src), str(dst))
            return
        img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img)
    except Exception:
        shutil.copy(str(src), str(dst))


def main():
    source = Path(SOURCE_DIR)

    print("\n" + "="*60)
    print("  🌾 Rice Dataset Copier")
    print("="*60)

    # ── Check if path exists ──
    if not source.exists():
        print(f"\n  [ERROR] Path not found: {source}")
        print("\n  The zip file is NOT extracted yet.")
        print("\n  Fix: Open PowerShell and run:")
        print(f'  Expand-Archive -Path "C:\\Users\\KIIT0001\\Downloads\\archive (1).zip" '
              f'-DestinationPath "C:\\Users\\KIIT0001\\Downloads\\Rice_Image_Dataset" -Force')
        print("\n  Then run this script again.")
        return

    # ── Auto-find correct sub-folder ──
    rice_root = auto_find_rice_root(source)
    print(f"\n  Source root : {rice_root}")
    print(f"  Destination : {DEST_DIR}")

    # ── List what's inside ──
    print(f"\n  Contents of source:")
    for item in sorted(rice_root.iterdir()):
        icon = "📁" if item.is_dir() else "📄"
        print(f"    {icon} {item.name}")

    # ── Find variety folders ──
    variety_folders = []
    for item in rice_root.iterdir():
        if item.is_dir() and item.name in RICE_VARIETIES:
            variety_folders.append(item)

    if not variety_folders:
        print(f"\n  [ERROR] Could not find Arborio/Basmati/etc folders in:")
        print(f"          {rice_root}")
        print(f"\n  Make sure the zip is fully extracted first.")
        return

    print(f"\n  Found {len(variety_folders)} variety folders\n")

    # ── Copy images ──
    total = 0
    for variety_folder in sorted(variety_folders):
        dest_folder = DEST_DIR / variety_folder.name
        dest_folder.mkdir(parents=True, exist_ok=True)

        # Collect all images
        images = []
        for ext in IMAGE_EXTENSIONS:
            images.extend(list(variety_folder.glob(f"*{ext}")))
            images.extend(list(variety_folder.glob(f"*{ext.upper()}")))

        if not images:
            print(f"  [WARN] No images in {variety_folder.name}")
            continue

        # Sample and copy
        selected = random.sample(images, min(IMAGES_PER_VARIETY, len(images)))
        copied   = 0

        for i, img_path in enumerate(selected):
            dst = dest_folder / f"rice_{variety_folder.name.lower()}_{i+1:04d}.jpg"
            copy_and_resize(img_path, dst)
            copied += 1

        total += copied
        print(f"  ✅ Rice/{variety_folder.name:<15} → {copied} images → {dest_folder}")

    # ── Final summary ──
    print("\n" + "="*60)
    print(f"  Total images copied : {total}")
    print("="*60)

    print("\n  Verifying destination:")
    for vdir in sorted(DEST_DIR.iterdir()):
        if vdir.is_dir():
            count = len(list(vdir.glob("*.jpg"))) + len(list(vdir.glob("*.png")))
            status = "✅" if count >= 40 else "⚠️"
            print(f"    {status} Rice/{vdir.name:<15} {count} images")

    print(f"\n  ✅ Rice dataset ready in:")
    print(f"     {DEST_DIR}")
    print(f"\n  Next step:")
    print(f"     python ml/training/train_models.py --task crop")


if __name__ == "__main__":
    main()