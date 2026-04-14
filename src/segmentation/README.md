# Segmentation Module — Priyanshu

Labels every pixel of a person image into 6 classes using a U-Net.

## Classes
| Value | Class        |
|-------|--------------|
| 0     | background   |
| 1     | skin         |
| 2     | hair         |
| 3     | upper_cloth  |
| 4     | lower_cloth  |
| 5     | shoes        |

## Run standalone smoke test
```bash
conda activate tryon
python src/segmentation/test_run.py
# With trained weights:
python src/segmentation/test_run.py --weights weights/segmentation/unet.pth
```

## Train
```bash
# Dataset must have: <root>/images/*.jpg  and  <root>/masks/*.png
python src/segmentation/train.py \
    --data data/VITON/train \
    --epochs 50 \
    --batch_size 4 \
    --save weights/segmentation/unet.pth
```
Target: **IoU > 0.80** on validation set.

## Usage in code
```python
from src.segmentation.segment import Segmenter

seg = Segmenter(weights_path='weights/segmentation/unet.pth')
result = seg.predict(image)   # image: (256,192,3) RGB uint8

result['body_mask']   # (256,192) uint8 binary — where the person is
result['cloth_mask']  # (256,192) uint8 binary — where upper clothing is
result['full_seg']    # (256,192) uint8 values 0-5 — full class map
```

## Dataset prep (ModaNet → 6 classes)
ModaNet has 20 categories. Map them to the 6 classes above before training.
Suggested mapping:
- bag, belt, boots, footwear → shoes (5)
- outer, dress, jumpsuit, top, shirt, blouse, vest → upper_cloth (3)
- pants, shorts, skirt, leggings → lower_cloth (4)
- hair → hair (2)
- skin/face → skin (1)
- everything else → background (0)

## Notes
- Input must be RGB uint8 (256×192)
- Weights not included — train first or ask Team Lead for pretrained weights
- Downstream: `body_mask` → Synthesis (Muskan), `cloth_mask` → Warping (Aditya)
