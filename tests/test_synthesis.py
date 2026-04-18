import numpy as np
import pytest
from src.synthesis.synthesize import Synthesizer


class TestSynthesizer:

    def test_output_keys(self, dummy_person, dummy_warped_cloth,
                         dummy_pose_map, dummy_body_mask):
        """Output dict must have exactly this one key."""
        synth = Synthesizer(weights_path=None)
        result = synth.predict(dummy_person, dummy_warped_cloth, 
                              dummy_pose_map, dummy_body_mask)
        assert 'try_on_image' in result
        assert len(result) == 1

    def test_output_shape(self, dummy_person, dummy_warped_cloth,
                          dummy_pose_map, dummy_body_mask):
        """try_on_image must be (256, 192, 3)."""
        synth = Synthesizer(weights_path=None)
        result = synth.predict(dummy_person, dummy_warped_cloth,
                              dummy_pose_map, dummy_body_mask)
        assert result['try_on_image'].shape == (256, 192, 3)

    def test_output_dtype(self, dummy_person, dummy_warped_cloth,
                          dummy_pose_map, dummy_body_mask):
        """try_on_image must be uint8."""
        synth = Synthesizer(weights_path=None)
        result = synth.predict(dummy_person, dummy_warped_cloth,
                              dummy_pose_map, dummy_body_mask)
        assert result['try_on_image'].dtype == np.uint8

    def test_pixel_value_range(self, dummy_person, dummy_warped_cloth,
                               dummy_pose_map, dummy_body_mask):
        """Pixel values must be 0-255."""
        synth = Synthesizer(weights_path=None)
        result = synth.predict(dummy_person, dummy_warped_cloth,
                              dummy_pose_map, dummy_body_mask)
        assert result['try_on_image'].min() >= 0
        assert result['try_on_image'].max() <= 255

    def test_wrong_input_shape_raises(self):
        """Wrong input shapes should raise AssertionError."""
        synth = Synthesizer(weights_path=None)
        
        with pytest.raises(AssertionError):
            # Wrong person shape
            synth.predict(
                np.zeros((100, 100, 3), dtype=np.uint8),
                np.zeros((256, 192, 3), dtype=np.uint8),
                np.zeros((256, 192, 3), dtype=np.uint8),
                np.zeros((256, 192), dtype=np.uint8)
            )

    def test_inference_time(self, dummy_person, dummy_warped_cloth,
                           dummy_pose_map, dummy_body_mask):
        """Inference should be reasonably fast (<1000ms)."""
        import time
        synth = Synthesizer(weights_path=None)
        
        start_time = time.time()
        result = synth.predict(dummy_person, dummy_warped_cloth,
                              dummy_pose_map, dummy_body_mask)
        inference_time = (time.time() - start_time) * 1000
        
        assert inference_time < 1000  # Target: <1000ms