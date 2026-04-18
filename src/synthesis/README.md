# Image Synthesis Module

**Owner:** Muskan  
**Status:** Architecture complete, needs training  
**Performance:** TBD (target: <1000ms)

## Overview

The synthesis module uses a U-Net Generator with PatchGAN Discriminator (Pix2Pix style) to create the final try-on image by combining:
- **Input:** Person image + warped garment + pose map + body mask (10 channels)
- **Output:** Final try-on image (3 channels RGB)
- **Architecture:** U-Net encoder-decoder with skip connections + adversarial training

## Architecture

```
U-Net Generator (Pix2Pix)
├── Encoder: 4 levels (64→128→256→512)
├── Bottleneck: 1024 features
├── Decoder: 4 levels with skip connections
└── Output: Tanh activation → [-1, 1] range

PatchGAN Discriminator (70×70)
├── Input: person(3) + try_on(3) = 6 channels
├── Layers: 64→128→256→1
└── Output: Patch-wise real/fake classification
```

## Training Requirements

### Dataset Structure
```
data/VITON/
├── train_pairs.txt          # person_img cloth_img pairs
├── train/
│   ├── image/              # person images (ground truth)
│   ├── cloth/              # garment images
│   ├── openpose_json/      # pose keypoints
│   └── image-parse-v3/     # segmentation masks
└── test/ (same structure)
```

### Training Command
```bash
# Train on VITON dataset
conda run -n tryon python src/synthesis/train.py \
    --data_root data/VITON \
    --batch_size 4 \
    --epochs 50 \
    --lr 2e-4 \
    --lambda_l1 100 \
    --save_dir weights/synthesis

# Monitor training
tensorboard --logdir weights/synthesis/logs
```

## Usage

```python
from src.synthesis.synthesize import Synthesizer

# Initialize (with or without trained weights)
synth = Synthesizer('weights/synthesis/generator_best.pth')

# Predict
result = synth.predict(person, warped_cloth, pose_map, body_mask)
try_on_image = result['try_on_image']  # (256,192,3) uint8
```

## Testing

```bash
# Test module performance
conda run -n tryon python src/synthesis/test_run.py

# Run unit tests
conda run -n tryon python -m pytest tests/test_synthesis.py -v
```

## Current Status

- ✅ **Architecture:** U-Net Generator + PatchGAN Discriminator implemented
- ✅ **Interface:** Follows interface_contract.py specification
- ⚠️ **Performance:** Not yet measured (target <1000ms)
- ⚠️ **Training:** Needs VITON dataset and training run
- ⚠️ **Weights:** No trained weights yet (using random initialization)

## Next Steps

1. **Prepare VITON dataset** in required format
2. **Run training script** for 50 epochs with adversarial loss
3. **Evaluate synthesis quality** on test set (FID, SSIM metrics)
4. **Integrate trained weights** into pipeline

## Technical Details

- **Input Channels:** 10 (person:3 + warped_cloth:3 + pose_map:3 + body_mask:1)
- **Output Channels:** 3 (RGB try-on image)
- **Loss Function:** Adversarial + 100×L1 for photorealism
- **Optimization:** Adam optimizer, lr=2e-4, betas=(0.5, 0.999)
- **Memory:** ~4GB GPU memory for batch_size=4
- **Training Strategy:** Alternating generator/discriminator updates