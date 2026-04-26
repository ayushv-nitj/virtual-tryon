"""
Dataset Preparation Script — Priyanshu
========================================
Supports both VITON (original) and VITON-HD datasets.
Remaps parse maps → our 6-class format and resizes to 256×192.

Run from project root AFTER downloading from Kaggle:
    conda activate tryon

    # For VITON-HD (recommended):
    python src/segmentation/prepare_dataset.py --dataset vitonhd

    # For original VITON:
    python src/segmentation/prepare_dataset.py --dataset viton

    # Quick test (500 images only):
    python src/segmentation/prepare_dataset.py --dataset vitonhd --max 500

Expected input paths:
    VITON-HD : data/VITON-HD/train/image/  +  data/VITON-HD/train/image-parse-v3/
    VITON    : data/VITON/train/image/     +  data/VITON/train/image-parse/

Output (same for both, ready for train.py):
    data/train/images/    ← resized to 256×192
    data/train/masks/     ← remapped to 6 classes, resized to 256×192
    data/val/images/
    data/val/masks/

Our 6 classes:
    0 = background
    1 = skin
    2 = hair
    3 = upper_cloth
    4 = lower_cloth
    5 = shoes
"""

import os
import argparse
import numpy as np
import cv2
from pathlib import Path

# ── Target size (512×384 for quality/memory balance) ────────────
# 4x better than 256×192, fits in GPU memory unlike 1024×768
OUT_W, OUT_H = 512, 384

# ── VITON-HD class mapping (20 classes → 6) ──────────────────
# Source: https://github.com/shadow2496/VITON-HD
# 0=background, 1=hat, 2=hair, 3=sunglasses, 4=upper-clothes,
# 5=skirt, 6=pants, 7=dress, 8=belt, 9=left-shoe, 10=right-shoe,
# 11=face, 12=left-leg, 13=right-leg, 14=left-arm, 15=right-arm,
# 16=bag, 17=scarf, 18=neck, 19=left-hand / right-hand (some versions)
REMAP_VITONHD = {
    0:  0,   # background   → background
    1:  1,   # hat          → skin (head region)
    2:  2,   # hair         → hair
    3:  1,   # sunglasses   → skin (face)
    4:  3,   # upper-cloth  → upper_cloth
    5:  4,   # skirt        → lower_cloth
    6:  4,   # pants        → lower_cloth
    7:  3,   # dress        → upper_cloth
    8:  4,   # belt         → lower_cloth
    9:  5,   # left shoe    → shoes
    10: 5,   # right shoe   → shoes
    11: 1,   # face         → skin
    12: 1,   # left leg     → skin
    13: 1,   # right leg    → skin
    14: 1,   # left arm     → skin
    15: 1,   # right arm    → skin
    16: 0,   # bag          → background
    17: 3,   # scarf        → upper_cloth
    18: 1,   # neck         → skin
    19: 1,   # hands        → skin
}

# ── Original VITON class mapping (18 classes → 6) ────────────
REMAP_VITON = {
    0:  0, 1:  1, 2:  2, 3:  1, 4:  3,
    5:  4, 6:  4, 7:  3, 8:  4, 9:  5,
    10: 5, 11: 1, 12: 1, 13: 1, 14: 1,
    15: 1, 16: 0, 17: 3,
}


def make_lut(remap: dict) -> np.ndarray:
    """Build a 256-entry lookup table for fast pixel remapping."""
    lut = np.zeros(256, dtype=np.uint8)
    for old, new in remap.items():
        lut[old] = new
    return lut


def prepare(dataset: str, max_samples: int = None, val_split: float = 0.1):

    # ── Resolve paths based on dataset type ──────────────────
    if dataset == 'vitonhd':
        raw_root  = Path('data/VITON-HD/train')
        parse_dir = raw_root / 'image-parse-v3'
        remap     = REMAP_VITONHD
        parse_ext = '.png'
    else:
        raw_root  = Path('data/VITON/train')
        parse_dir = raw_root / 'image-parse'
        remap     = REMAP_VITON
        parse_ext = '.png'

    img_dir = raw_root / 'image'

    # ── Validate ──────────────────────────────────────────────
    if not img_dir.exists():
        print(f"\nERROR: {img_dir} not found.")
        _print_download_instructions(dataset)
        return

    if not parse_dir.exists():
        print(f"\nERROR: {parse_dir} not found.")
        _print_download_instructions(dataset)
        return

    lut = make_lut(remap)

    # ── Output dirs ───────────────────────────────────────────
    out_train_img  = Path('data/train/images')
    out_train_mask = Path('data/train/masks')
    out_val_img    = Path('data/val/images')
    out_val_mask   = Path('data/val/masks')
    for d in [out_train_img, out_train_mask, out_val_img, out_val_mask]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Collect files ─────────────────────────────────────────
    all_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith(('.jpg', '.png'))
    ])
    if max_samples:
        all_files = all_files[:max_samples]

    n_val   = max(1, int(len(all_files) * val_split))
    n_train = len(all_files) - n_val
    val_set = set(all_files[-n_val:])

    print(f"Dataset : {dataset.upper()}")
    print(f"Total   : {len(all_files)} | Train: {n_train} | Val: {n_val}")
    print(f"Resizing: {OUT_W}×{OUT_H}")
    print("Processing...\n")

    ok = skipped = 0

    for i, fname in enumerate(all_files):
        stem = Path(fname).stem

        # ── Load + resize image ───────────────────────────────
        img = cv2.imread(str(img_dir / fname))
        if img is None:
            skipped += 1
            continue
        img = cv2.resize(img, (OUT_W, OUT_H))

        # ── Load parse map ────────────────────────────────────
        # Try direct grayscale first
        parse_path = parse_dir / (stem + parse_ext)
        if not parse_path.exists():
            skipped += 1
            continue

        parse = cv2.imread(str(parse_path), cv2.IMREAD_GRAYSCALE)

        if parse is None:
            skipped += 1
            continue

        # VITON-HD parse maps are sometimes stored as RGB
        # where the actual label is in the R channel
        if parse.max() == 0:
            parse_rgb = cv2.imread(str(parse_path))
            if parse_rgb is not None:
                parse = parse_rgb[:, :, 2]  # R channel (BGR order)

        parse = cv2.resize(parse, (OUT_W, OUT_H),
                           interpolation=cv2.INTER_NEAREST)

        # ── Remap classes ─────────────────────────────────────
        mask = lut[parse]

        # ── Morphological cleanup ─────────────────────────────
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # ── Save ──────────────────────────────────────────────
        is_val = fname in val_set
        out_i  = out_val_img   if is_val else out_train_img
        out_m  = out_val_mask  if is_val else out_train_mask

        cv2.imwrite(str(out_i / fname),             img)
        cv2.imwrite(str(out_m / (stem + '.png')),   mask)
        ok += 1

        if (i + 1) % 500 == 0:
            print(f"  [{i+1}/{len(all_files)}] processed...")

    print(f"\nDone. Processed: {ok} | Skipped: {skipped}")
    print(f"Train → {out_train_img} ({n_train} images)")
    print(f"Val   → {out_val_img}   ({n_val} images)")

    _verify(out_train_img, out_train_mask)


def _verify(img_dir: Path, mask_dir: Path, n: int = 3):
    """Sanity check on a few samples."""
    print("\n── Verification ──────────────────────────────────────")
    files = sorted(os.listdir(img_dir))[:n]
    all_ok = True
    for fname in files:
        stem  = Path(fname).stem
        img   = cv2.imread(str(img_dir  / fname))
        mask  = cv2.imread(str(mask_dir / (stem + '.png')), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print(f"  MISSING: {fname}")
            all_ok = False
            continue
        classes   = np.unique(mask)
        valid     = all(c <= 5 for c in classes)
        all_ok   &= valid
        body_pct  = (mask > 0).mean() * 100
        print(f"  {fname}: img={img.shape} mask={mask.shape} "
              f"classes={classes} valid={valid} body={body_pct:.1f}%")
    print(f"\n{'✅ All checks passed' if all_ok else '❌ Some checks failed'}")
    print("──────────────────────────────────────────────────────")


def _print_download_instructions(dataset: str):
    if dataset == 'vitonhd':
        print("\nDownload VITON-HD from Kaggle:")
        print("  https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset")
        print("\nExtract so you have:")
        print("  data/VITON-HD/train/image/")
        print("  data/VITON-HD/train/image-parse-v3/")
    else:
        print("\nDownload VITON from Kaggle:")
        print("  https://www.kaggle.com/datasets/rkuo2000/viton")
        print("\nExtract so you have:")
        print("  data/VITON/train/image/")
        print("  data/VITON/train/image-parse/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',   choices=['viton', 'vitonhd'],
                        default='vitonhd',
                        help='Which dataset to prepare (default: vitonhd)')
    parser.add_argument('--max',       type=int,   default=None,
                        help='Limit number of images (e.g. 500 for quick test)')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Fraction of data to use for validation (default: 0.1)')
    args = parser.parse_args()
    prepare(args.dataset, args.max, args.val_split)
