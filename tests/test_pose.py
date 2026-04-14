import numpy as np
import pytest
from src.pose.estimator import PoseEstimator


class TestPoseEstimator:

    def test_output_keys(self, dummy_person):
        estimator = PoseEstimator()
        result = estimator.predict(dummy_person)
        assert 'keypoints' in result
        assert 'pose_map' in result

    def test_keypoints_shape(self, dummy_person):
        estimator = PoseEstimator()
        result = estimator.predict(dummy_person)
        assert result['keypoints'].shape == (17, 3)

    def test_keypoints_dtype(self, dummy_person):
        estimator = PoseEstimator()
        result = estimator.predict(dummy_person)
        assert result['keypoints'].dtype == np.float32

    def test_pose_map_shape(self, dummy_person):
        estimator = PoseEstimator()
        result = estimator.predict(dummy_person)
        assert result['pose_map'].shape == (256, 192, 3)

    def test_confidence_range(self, dummy_person):
        estimator = PoseEstimator()
        result = estimator.predict(dummy_person)
        conf = result['keypoints'][:, 2]
        assert conf.min() >= 0.0
        assert conf.max() <= 1.0
