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
        for (i, j) in self.COCO_CONNECTIONS:
            if keypoints[i][2] > 0.5 and keypoints[j][2] > 0.5:
                p1 = (int(keypoints[i][0]), int(keypoints[i][1]))
                p2 = (int(keypoints[j][0]), int(keypoints[j][1]))
                cv2.line(image, p1, p2, (0, 255, 0), 2)
        for kpt in keypoints:
            if kpt[2] > 0.5:
                cv2.circle(image, (int(kpt[0]), int(kpt[1])), 5, (0,0,255), -1)
        return image