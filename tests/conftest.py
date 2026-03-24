import pytest
import numpy as np

@pytest.fixture
def dummy_person():
    """Standard person image — (256, 192, 3) RGB uint8"""
    return np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)

@pytest.fixture
def dummy_garment():
    """Standard garment image — (256, 192, 3) RGB uint8"""
    return np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)

@pytest.fixture
def dummy_keypoints():
    """17 keypoints — (17, 3) float32 (x, y, confidence)"""
    return np.random.rand(17, 3).astype(np.float32)

@pytest.fixture
def dummy_body_mask():
    """Binary body mask — (256, 192) uint8"""
    return np.random.randint(0, 2, (256, 192), dtype=np.uint8)

@pytest.fixture
def dummy_pose_map():
    """Pose heatmap image — (256, 192, 3) uint8"""
    return np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)

@pytest.fixture
def dummy_warped_cloth():
    """Warped garment — (256, 192, 3) uint8"""
    return np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)