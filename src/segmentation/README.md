# Segmentation Module — Priyanshu

Labels every pixel of a person image into 6 classes using a U-Net trained from scratch.

## Classes
| Value | Class       |
|-------|-------------|
| 0     | background  |
| 1     | skin        |
| 2     | hair        |
| 3     | upper_cloth |
| 4     | lower_cloth |
| 5     | shoes       |

---

## Step 1 — Download VITON-HD from Kaggle

Go to: https://www.kaggle.com/datasets/marquis03/high-resolution-viton-zalando-dataset

Download and extract so your folder looks like:
```
data/VITON-HD/
  train/
    image/            ← person photos (1024×768)
    image-parse-v3/   ← segmentation maps (PNG, values 0-19)
    cloth/
    cloth-mask/
    agnostic-v3.2/
    openpose-img/
    openpose-json/
  test/
    (same structure)
```

---

## Step 2 — Prepare dataset (remap 20 → 6 classes, resize to 256×192)

```bash
conda activate tryon

# Full VITON-HD dataset
python src/segmentation/prepare_dataset.py --dataset vitonhd

# Quick test run (500 images only)
python src/segmentation/prepare_dataset.py --dataset vitonhd --max 500
```

This creates:
```
data/train/images/   ← resized to 256×192
data/train/masks/    ← remapped 6-class masks
data/val/images/
data/val/masks/
```

---

## Step 3 — Train U-Net from scratch

```bash
# Full training (recommended: GPU)
python src/segmentation/train.py \
    --data data/train \
    --epochs 50 \
    --batch_size 8 \
    --lr 0.001 \
    --save weights/segmentation/unet.pth

# Quick sanity run (CPU, small batch)
python src/segmentation/train.py \
    --data data/train \
    --epochs 5 \
    --batch_size 2 \
    --save weights/segmentation/unet_test.pth
```

Target: **IoU > 0.80** on validation set.

**No GPU locally?** Train on Kaggle:
- Upload this repo as a Kaggle dataset
- Use a Kaggle notebook with GPU T4 (free)
- Run the train command above
- Download `unet.pth` and put it in `weights/segmentation/`

---

## Step 4 — Verify with smoke test

```bash
python src/segmentation/test_run.py --weights weights/segmentation/unet.pth
```

Outputs colour overlays to `results/samples/seg_*.jpg`

---

## Usage in pipeline

```python
from src.segmentation.segment import Segmenter

seg = Segmenter(weights_path='weights/segmentation/unet.pth')
result = seg.predict(image)   # image: (256,192,3) RGB uint8

result['body_mask']   # (256,192) uint8 binary
result['cloth_mask']  # (256,192) uint8 binary
result['full_seg']    # (256,192) uint8 values 0-5
```

---

## VITON-HD class remapping reference (20 → 6)

| VITON-HD class | Label        | → Our class   |
|----------------|--------------|---------------|
| 0              | background   | 0 background  |
| 1              | hat          | 1 skin        |
| 2              | hair         | 2 hair        |
| 3              | sunglasses   | 1 skin        |
| 4              | upper-cloth  | 3 upper_cloth |
| 5              | skirt        | 4 lower_cloth |
| 6              | pants        | 4 lower_cloth |
| 7              | dress        | 3 upper_cloth |
| 8              | belt         | 4 lower_cloth |
| 9              | left shoe    | 5 shoes       |
| 10             | right shoe   | 5 shoes       |
| 11             | face         | 1 skin        |
| 12             | left leg     | 1 skin        |
| 13             | right leg    | 1 skin        |
| 14             | left arm     | 1 skin        |
| 15             | right arm    | 1 skin        |
| 16             | bag          | 0 background  |
| 17             | scarf        | 3 upper_cloth |
| 18             | neck         | 1 skin        |
| 19             | hands        | 1 skin        |
