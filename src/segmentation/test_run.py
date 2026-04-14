"""
Priyanshu — Standalone smoke test for Segmenter.
Run from project root:
    conda activate tryon
    python src/segmentation/test_run.py

Optionally pass trained weights:
    python src/segmentation/test_run.py --weights weights/segmentation/unet.pth
"""

import argparse
import os
import time
import cv2
import numpy as np
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from src.segmentation.segment import Segmenter

SAMPLE_DIR = 'data/samples/persons'
OUTPUT_DIR = 'results/samples'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run(weights_path=None):
    seg = Segmenter(weights_path=weights_path)

    sample_images = [f for f in os.listdir(SAMPLE_DIR) if f.endswith('.jpg')]
    times = []

    for fname in sample_images:
        path = os.path.join(SAMPLE_DIR, fname)
        img  = cv2.imread(path)
        img  = cv2.resize(img, (192, 256))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        t0      = time.time()
        result  = seg.predict(img)
        elapsed = (time.time() - t0) * 1000
        times.append(elapsed)

        # ── Shape / value checks ──────────────────────────────
        assert result['body_mask'].shape  == (256, 192), "body_mask shape wrong"
        assert result['cloth_mask'].shape == (256, 192), "cloth_mask shape wrong"
        assert result['full_seg'].shape   == (256, 192), "full_seg shape wrong"
        assert set(np.unique(result['body_mask'])).issubset({0, 1}),  "body_mask not binary"
        assert set(np.unique(result['cloth_mask'])).issubset({0, 1}), "cloth_mask not binary"
        assert result['full_seg'].min() >= 0 and result['full_seg'].max() <= 5, \
            "full_seg values out of range"

        # ── Save colour overlay ───────────────────────────────
        vis = seg.visualise(result['full_seg'])
        overlay = cv2.addWeighted(
            cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 0.5, vis, 0.5, 0
        )
        cv2.imwrite(os.path.join(OUTPUT_DIR, f'seg_{fname}'), overlay)

        # ── Save individual masks ─────────────────────────────
        cv2.imwrite(os.path.join(OUTPUT_DIR, f'body_mask_{fname}'),
                    result['body_mask'] * 255)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f'cloth_mask_{fname}'),
                    result['cloth_mask'] * 255)

        body_pct  = result['body_mask'].mean() * 100
        cloth_pct = result['cloth_mask'].mean() * 100
        print(f"  {fname}: {elapsed:.1f}ms | "
              f"body={body_pct:.1f}% | cloth={cloth_pct:.1f}%")

    avg_ms = sum(times) / len(times)
    print(f"\nAvg inference time: {avg_ms:.1f}ms")
    print("All shape/value checks PASSED ✅")
    print(f"Outputs saved to {OUTPUT_DIR}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=None,
                        help='Path to trained unet.pth (optional)')
    args = parser.parse_args()
    run(args.weights)
