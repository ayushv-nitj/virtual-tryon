import sys, os
sys.path.insert(0, os.getcwd())
import cv2
import numpy as np
from src.pose.estimator import PoseEstimator

estimator = PoseEstimator()
dummy = np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)
result = estimator.predict(dummy)
print('keypoints shape:', result['keypoints'].shape)
print('pose_map shape:', result['pose_map'].shape)
print('PASSED' if result['keypoints'].shape == (17,3) else 'FAILED')