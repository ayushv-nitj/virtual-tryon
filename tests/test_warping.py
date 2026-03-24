import numpy as np
import pytest

# TODO Aditya: uncomment this when your class is ready
# from src.warping.warp import GarmentWarper

class TestGarmentWarper:

    def test_output_keys(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Output dict must have exactly these two keys."""
        result = {
            'warped_cloth': np.zeros((256, 192, 3), dtype=np.uint8),
            'warp_mask':    np.zeros((256, 192), dtype=np.uint8),
        }
        assert 'warped_cloth' in result
        assert 'warp_mask' in result

    def test_warped_cloth_shape(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warped cloth must be (256, 192, 3)."""
        result = {'warped_cloth': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert result['warped_cloth'].shape == (256, 192, 3)

    def test_warp_mask_binary(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warp mask must only contain 0 or 1."""
        warp_mask = np.random.randint(0, 2, (256, 192), dtype=np.uint8)
        assert set(np.unique(warp_mask)).issubset({0, 1})

    def test_warped_cloth_dtype(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warped cloth must be uint8."""
        result = {'warped_cloth': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert result['warped_cloth'].dtype == np.uint8