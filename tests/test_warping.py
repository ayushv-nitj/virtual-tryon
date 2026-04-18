import numpy as np
import pytest
from src.warping.warp import GarmentWarper


class TestGarmentWarper:

    def test_output_keys(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Output dict must have exactly these two keys."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        assert 'warped_cloth' in result
        assert 'warp_mask' in result
        assert len(result) == 2

    def test_warped_cloth_shape(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warped cloth must be (256, 192, 3)."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        assert result['warped_cloth'].shape == (256, 192, 3)

    def test_warp_mask_shape(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warp mask must be (256, 192)."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        assert result['warp_mask'].shape == (256, 192)

    def test_warp_mask_binary(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warp mask must only contain 0 or 1."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        unique_vals = np.unique(result['warp_mask'])
        assert len(unique_vals) <= 2
        assert all(val in [0, 1] for val in unique_vals)

    def test_warped_cloth_dtype(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warped cloth must be uint8."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        assert result['warped_cloth'].dtype == np.uint8

    def test_warp_mask_dtype(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Warp mask must be uint8."""
        warper = GarmentWarper(weights_path=None)
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        assert result['warp_mask'].dtype == np.uint8

    def test_wrong_input_shape_raises(self):
        """Wrong input shapes should raise AssertionError."""
        warper = GarmentWarper(weights_path=None)
        
        with pytest.raises(AssertionError):
            # Wrong garment shape
            warper.predict(
                np.zeros((100, 100, 3), dtype=np.uint8),
                np.zeros((256, 192), dtype=np.uint8),
                np.zeros((17, 3), dtype=np.float32)
            )
        
        with pytest.raises(AssertionError):
            # Wrong body_mask shape
            warper.predict(
                np.zeros((256, 192, 3), dtype=np.uint8),
                np.zeros((100, 100), dtype=np.uint8),
                np.zeros((17, 3), dtype=np.float32)
            )
        
        with pytest.raises(AssertionError):
            # Wrong keypoints shape
            warper.predict(
                np.zeros((256, 192, 3), dtype=np.uint8),
                np.zeros((256, 192), dtype=np.uint8),
                np.zeros((10, 3), dtype=np.float32)
            )

    def test_inference_time(self, dummy_garment, dummy_keypoints, dummy_body_mask):
        """Inference should be reasonably fast (<500ms)."""
        import time
        warper = GarmentWarper(weights_path=None)
        
        start_time = time.time()
        result = warper.predict(dummy_garment, dummy_body_mask, dummy_keypoints)
        inference_time = (time.time() - start_time) * 1000
        
        assert inference_time < 500  # Target: <500ms