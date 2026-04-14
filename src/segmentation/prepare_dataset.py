"""
Dataset Preparation Script — Priyanshu
========================================
Remaps VITON parse maps (18 classes) → our 6-class format,
then organises images + masks into the structure train.py expects.

Run from project root AFTER downloading VITON from Kaggle:
    conda activate tryon
    python src/segmentation/prepare_dataset.py

Input  (VITON raw):
    data/VITON/train/image/          ← person images (.jpg)
    data/VITON/train/image-parse/    ← parse maps (.png, values 0-17)

Output (ready for train.py):
    data/VITON/train/images/         ← copied person images
    data/VITON/train/masks/          ← remapped 6-class masks

VITON 18-class → our 6-class mapping:
    0  background  → 0  background
    1  hat         → 1  skin  (head region)
    2  hair        → 2  hair
    3  sunglasses  → 1  skin  (face region)
    4  upper-cloth → 3  upper_cloth
    5  skirt       → 4  lower_cloth
    6  pants       → 4  lower_cloth
    7  dress       → 3  upper_cloth  (treat dress as upper)
    8  belt        → 4  lower_cloth
    9  left shoe   → 5  shoes
    10 right shoe  → 5  shoes
    11 face        → 1  skin
    12 left leg    → 1  skin
    13 right leg   → 1  skin
    14 left arm    → 1  skin
    15 right arm   → 1  skin
    16 bag         → 0  background
    17 scarf       → 3  upper_cloth
"""

import os
import shutil
import numpy as np
import cv2
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────
VITON_ROOT   = Path('data/VITON/train')
RAW_IMGS     = VITON_ROOT / 'image'
RAW_PARSE    = VITON_ROOT / 'image-parse'
OUT_IMGS     = VITON_ROOT / 'images'
OUT_MASKS    = VITON_ROOT / 'masks'

# ── Class mapping: VITON (0-17) → ours (0-5) ─────────────────
# 0=background, 1=skin, 2=hair, 3=upper_cloth, 4=lower_cloth, 5=shoes
REMAP = {
    0:  0,   # background  → background
    1:  1,   # hat         → skin (head)
    2:  2,   # hair        → hair
    3:  1,   # sunglasses  → skin (face)
    4:  3,   # upper-cloth → upper_cloth
    5:  4,   # skirt       → lower_cloth
    6:  4,   # pants       → lower_cloth
    7:  3,   # dress       → upper_cloth
    8:  4,   # belt        → lower_cloth
    9:  5,   # left shoe   → shoes
    10: 5,   # right shoe  → shoes
    11: 1,   # face        → skin
    12: 1,   # left leg    → skin
    13: 1,   # right leg   → skin
    14: 1,   # left arm    → skin
    15: 1,   # right arm   → skin
    16: 0,   # bag         → background
    17: 3,   # scarf       → upper_cloth
}

# Build lookup table for fast remapping (index = old class, value = new class)
LUT = np.zeros(256, dtype=np.uint8)
for old, new in REMAP.items():
    LUT[old] = new


def prepare(max_samples: int = None, val_split: float = 0.1):
    """
    Args:
        max_samples: limit number of images (useful for quick test runs)
        val_split:   fraction to put in val/ instead of train/
    """
    # Check source dirs exist
    if not RAW_IMGS.exists():
        print(f"ERROR: {RAW_IMGS} not found.")
        print("Download VITON from https://www.kaggle.com/datasets/rkuo2000/viton")
        print("and extract to data/VITON/")
        return

    if not RAW_PARSE.exists():
        print(f"ERROR: {RAW_PARSE} not found.")
        print("Expected parse maps at data/VITON/train/image-parse/")
        return

    # Create output dirs
    train_img  = VITON_ROOT / 'images'
    train_mask = VITON_ROOT / 'masks'
    val_img    = VITON_ROOT.parent / 'val' / 'images'
    val_mask   = VITON_ROOT.parent / 'val' / 'masks'
    for d in [train_img, train_mask, val_img, val_mask]:
        d.mkdir(parents=True, exist_ok=True)

    # Get all image files
    all_files = sorted([f for f in os.listdir(RAW_IMGS)
                        if f.lower().endswith(('.jpg', '.png'))])
    if max_samples:
        all_files = all_files[:max_samples]

    n_val   = max(1, int(len(all_files) * val_split))
    n_train = len(all_files) - n_val
    val_set = set(all_files[-n_val:])

    print(f"Total: {len(all_files)} | Train: {n_train} | Val: {n_val}")
    print("Processing...")

    ok = 0
    skip = 0
    for fname in all_files:
        stem = Path(fname).stem

        # ── Load image ────────────────────────────────────────
        img_path = RAW_IMGS / fname
        img = cv2.imread(str(img_path))
        if img is None:
            skip += 1
            continue
        img = cv2.resize(img, (192, 256))

        # ── Load parse map ────────────────────────────────────
        # VITON parse maps are stored as RGB PNGs where R channel = class index
        parse_path = RAW_PARSE / (stem + '.png')
        if not parse_path.exists():
            # Some datasets use _segm.png suffix
            parse_path = RAW_PARSE / (stem + '_segm.png')
        if not parse_path.exists():
            skip += 1
            continue

        parse = cv2.imread(str(parse_path), cv2.IMREAD_GRAYSCALE)
        if parse is None:
            # Try loading as colour and take R channel (some VITON variants)
            parse_rgb = cv2.imread(str(parse_path))
            if parse_rgb is None:
                skip += 1
                continue
            parse = parse_rgb[:, :, 2]  # R channel in BGR = B index 2... use channel 0
            parse = parse_rgb[:, :, 0]

        parse = cv2.resize(parse, (192, 256), interpolation=cv2.INTER_NEAREST)

        # ── Remap classes ─────────────────────────────────────
        mask = LUT[parse]   # fast vectorised remap via lookup table

        # ── Save ──────────────────────────────────────────────
        is_val = fname in val_set
        out_i  = val_img  if is_val else train_img
        out_m  = val_mask if is_val else train_mask

        cv2.imwrite(str(out_i  / fname),            img)
        cv2.imwrite(str(out_m  / (stem + '.png')),  mask)
        ok += 1

    print(f"\nDone. Processed: {ok} | Skipped: {skip}")
    print(f"Train → {train_img}")
    print(f"Val   → {val_img}")
    _verify_sample(train_img, train_mask)


def _verify_sample(img_dir: Path, mask_dir: Path, n: int = 3):
    """Quick sanity check on a few samples."""
    print("\n── Verification ──────────────────────────────")
    files = sorted(os.listdir(img_dir))[:n]
    for fname in files:
        stem = Path(fname).stem
        img  = cv2.imread(str(img_dir  / fname))
        mask = cv2.imread(str(mask_dir / (stem + '.png')), cv2.IMREAD_GRAYSCALE)
        classes = np.unique(mask)
        print(f"  {fname}: img={img.shape} mask={mask.shape} "
              f"classes={classes} (all in 0-5: {all(c <= 5 for c in classes)})")
    print("──────────────────────────────────────────────")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--max',       type=int,   default=None,
                        help='Limit number of images (e.g. 500 for quick test)')
    parser.add_argument('--val_split', type=float, default=0.1)
    args = parser.parse_args()
    prepare(args.max, args.val_split)
