# Pose Estimation Module — Ishaan

Extracts 17 COCO body keypoints from a person image using MediaPipe.

## Run standalone
```bash
conda activate tryon
python src/pose/test_run.py
```

## Usage in code
```python
from src.pose.estimator import PoseEstimator

estimator = PoseEstimator(confidence=0.7)
result = estimator.predict(image)   # image: (256,192,3) RGB uint8

result['keypoints']  # (17,3) float32 — (x, y, confidence) per joint
result['pose_map']   # (256,192,3) uint8 — skeleton drawn on image
```

## COCO Keypoint Index
| Index | Joint         | Index | Joint        |
|-------|---------------|-------|--------------|
| 0     | nose          | 9     | left_wrist   |
| 1     | left_eye      | 10    | right_wrist  |
| 2     | right_eye     | 11    | left_hip     |
| 3     | left_ear      | 12    | right_hip    |
| 4     | right_ear     | 13    | left_knee    |
| 5     | left_shoulder | 14    | right_knee   |
| 6     | right_shoulder| 15    | left_ankle   |
| 7     | left_elbow    | 16    | right_ankle  |
| 8     | right_elbow   |       |              |

## Notes
- Confidence < 0.5 = joint not visible, treated as zero
- Input must be RGB (not BGR) — use `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` after loading with OpenCV
- Target inference: < 100ms per image on CPU
