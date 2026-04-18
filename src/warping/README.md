# Garment Warping Module

**Owner:** Aditya  
**Status:** Architecture complete, needs training  
**Performance:** 68.7ms inference (target: <500ms) ✅

## Overview

The warping module uses a Geometric Matching Module (GMM) to warp garments onto a person's body shape using:
- **Input:** Garment image + body mask + pose keypoints
- **Output:** Warped garment + warp mask
- **Architecture:** CNN feature extractors + TPS (Thin Plate Spline) transformation

## Architecture

```
GMM (Geometric Matching Module)
├── ClothExtractor: CNN(3→256 features)
├── BodyExtractor: CNN(4→256 features) [mask(1) + pose(3)]
├── Correlation: element-wise product
└── TPSEstimator: FC layers → control points → grid sampling
```

## Training Requirements

### Dataset Structure
```
data/VITON/
├── train_pairs.txt          # person_img cloth_img pairs
├── train/
│   ├── image/              # person images
│   ├── cloth/              # garment images  
│   ├── openpose_json/      # pose keypoints
│   └── image-parse-v3/     # segmentation masks
└── test/ (same structure)
```

### Training Command
```bash
# Train on VITON dataset
conda run -n tryon python src/warping/train.py \
    --data_root data/VITON \
    --batch_size 8 \
    --epochs 50 \
    --lr 1e-4 \
    --save_dir weights/warping

# Monitor training
tensorboard --logdir weights/warping/logs
```

## Usage

```python
from src.warping.warp import GarmentWarper

# Initialize (with or without trained weights)
warper = GarmentWarper('weights/warping/gmm_best.pth')

# Predict
result = warper.predict(garment, body_mask, keypoints)
warped_cloth = result['warped_cloth']  # (256,192,3) uint8
warp_mask = result['warp_mask']        # (256,192) binary
```

## Testing

```bash
# Test module performance
conda run -n tryon python src/warping/test_run.py

# Run unit tests  
conda run -n tryon python -m pytest tests/test_warping.py -v
```

## Current Status

- ✅ **Architecture:** GMM with TPS transformation implemented
- ✅ **Interface:** Follows interface_contract.py specification  
- ✅ **Performance:** 68.7ms inference time (well under 500ms target)
- ⚠️ **Training:** Needs VITON dataset and training run
- ⚠️ **Weights:** No trained weights yet (using random initialization)

## Next Steps

1. **Prepare VITON dataset** in required format
2. **Run training script** for 50 epochs
3. **Evaluate warping quality** on test set
4. **Integrate trained weights** into pipeline

## Technical Details

- **TPS Control Points:** 25 points for flexible transformation
- **Feature Resolution:** 32×24 (1/8 of input size)
- **Loss Function:** L1 + 0.1×L2 for smooth warping
- **Optimization:** Adam optimizer, lr=1e-4
- **Memory:** ~2GB GPU memory for batch_size=8