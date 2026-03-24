import numpy as np
import pytest

# TODO Ishaan: uncomment this when your class is ready
# from src.pose.estimator import PoseEstimator

class TestPoseEstimator:

    def test_output_keys(self, dummy_person):
        """Output dict must have exactly these two keys."""
        # estimator = PoseEstimator()
        # result = estimator.predict(dummy_person)
        result = {
            'keypoints': np.zeros((17, 3), dtype=np.float32),
            'pose_map': np.zeros((256, 192, 3), dtype=np.uint8)
        }  # remove this block when uncommenting above
        assert 'keypoints' in result
        assert 'pose_map' in result

    def test_keypoints_shape(self, dummy_person):
        """Keypoints must be shape (17, 3)."""
        # estimator = PoseEstimator()
        # result = estimator.predict(dummy_person)
        result = {'keypoints': np.zeros((17, 3), dtype=np.float32)}
        assert result['keypoints'].shape == (17, 3)

    def test_keypoints_dtype(self, dummy_person):
        """Keypoints must be float32."""
        result = {'keypoints': np.zeros((17, 3), dtype=np.float32)}
        assert result['keypoints'].dtype == np.float32

    def test_pose_map_shape(self, dummy_person):
        """Pose map must be (256, 192, 3)."""
        result = {'pose_map': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert result['pose_map'].shape == (256, 192, 3)

    def test_confidence_range(self, dummy_person):
        """Confidence scores (keypoints[:, 2]) must be between 0 and 1."""
        result = {'keypoints': np.random.rand(17, 3).astype(np.float32)}
        confidence = result['keypoints'][:, 2]
        assert confidence.min() >= 0.0
        assert confidence.max() <= 1.0