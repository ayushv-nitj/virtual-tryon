"""
Ishaan — Standalone smoke test for PoseEstimator.
Run from project root:
    conda run -n tryon python src/pose/test_run.py
"""
import cv2
import numpy as np
import time
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.pose.estimator import PoseEstimator

SAMPLE_DIR = 'data/samples/persons'
OUTPUT_DIR = 'results/samples'
os.makedirs(OUTPUT_DIR, exist_ok=True)

estimator = PoseEstimator()

# ── Test on actual sample images ─────────────────────────────
sample_images = [f for f in os.listdir(SAMPLE_DIR) if f.endswith('.jpg')]
times = []

for fname in sample_images:
    path = os.path.join(SAMPLE_DIR, fname)
    img  = cv2.imread(path)
    img  = cv2.resize(img, (192, 256))
    img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # load as RGB

    t0     = time.time()
    result = estimator.predict(img)
    elapsed = (time.time() - t0) * 1000
    times.append(elapsed)

    assert result['keypoints'].shape == (17, 3),  "keypoints shape wrong"
    assert result['keypoints'].dtype == np.float32, "keypoints dtype wrong"
    assert result['pose_map'].shape  == (256, 192, 3), "pose_map shape wrong"

    # Save skeleton overlay
    out_path = os.path.join(OUTPUT_DIR, f'pose_{fname}')
    cv2.imwrite(out_path, cv2.cvtColor(result['pose_map'], cv2.COLOR_RGB2BGR))
    print(f"  {fname}: {elapsed:.1f}ms | visible joints: {(result['keypoints'][:,2] > 0.5).sum()}/17")

avg_ms = sum(times) / len(times)
print(f"\nAvg inference time: {avg_ms:.1f}ms  (target < 100ms)")
print("All shape/dtype checks PASSED ✅" if avg_ms < 100 else
      f"⚠️  Avg {avg_ms:.1f}ms exceeds 100ms target")
