import mediapipe as mp
import numpy as np
import cv2

class PoseEstimator:
    COCO_CONNECTIONS = [
        (5,6),(5,7),(7,9),(6,8),(8,10),
        (5,11),(6,12),(11,12),
        (11,13),(13,15),(12,14),(14,16)
    ]

    def __init__(self, confidence=0.7):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            min_detection_confidence=confidence,
            min_tracking_confidence=confidence
        )

    def predict(self, image: np.ndarray) -> dict:
        """Input: (256,192,3) RGB uint8. Output: dict with keypoints + pose_map."""
        # Input is already RGB per interface contract - MediaPipe expects RGB
        results = self.pose.process(image)
        keypoints = self._extract_keypoints(results, image.shape)
        pose_map  = self._draw_skeleton(image.copy(), keypoints)
        return {'keypoints': keypoints, 'pose_map': pose_map}

    def _extract_keypoints(self, results, shape):
        H, W = shape[:2]
        kpts = np.zeros((17, 3), dtype=np.float32)
        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark[:17]):
                kpts[i] = [lm.x * W, lm.y * H, lm.visibility]
        return kpts

    def _draw_skeleton(self, image, keypoints):
        # Create a black background (matching training data)
        pose_map = np.zeros_like(image, dtype=np.uint8)
        
        # Draw keypoints as white circles (radius 4, matching train.py)
        for kpt in keypoints:
            if kpt[2] > 0.5:
                cv2.circle(pose_map, (int(kpt[0]), int(kpt[1])), 4, (255, 255, 255), -1)
        
        return pose_map