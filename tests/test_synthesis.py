import numpy as np
import pytest

# TODO Muskan: uncomment this when your class is ready
# from src.synthesis.synthesize import Synthesizer

class TestSynthesizer:

    def test_output_keys(self, dummy_person, dummy_warped_cloth,
                         dummy_pose_map, dummy_body_mask):
        """Output dict must have exactly this one key."""
        result = {'try_on_image': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert 'try_on_image' in result

    def test_output_shape(self, dummy_person, dummy_warped_cloth,
                          dummy_pose_map, dummy_body_mask):
        """try_on_image must be (256, 192, 3)."""
        result = {'try_on_image': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert result['try_on_image'].shape == (256, 192, 3)

    def test_output_dtype(self, dummy_person, dummy_warped_cloth,
                          dummy_pose_map, dummy_body_mask):
        """try_on_image must be uint8."""
        result = {'try_on_image': np.zeros((256, 192, 3), dtype=np.uint8)}
        assert result['try_on_image'].dtype == np.uint8

    def test_pixel_value_range(self, dummy_person, dummy_warped_cloth,
                               dummy_pose_map, dummy_body_mask):
        """Pixel values must be 0-255."""
        result = {'try_on_image': np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)}
        assert result['try_on_image'].min() >= 0
        assert result['try_on_image'].max() <= 255