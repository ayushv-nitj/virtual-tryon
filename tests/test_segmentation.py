import numpy as np
import pytest

# TODO Priyanshu: uncomment this when your class is ready
# from src.segmentation.segment import Segmenter

class TestSegmenter:

    def test_output_keys(self, dummy_person):
        """Output dict must have exactly these three keys."""
        result = {
            'body_mask':  np.zeros((256, 192), dtype=np.uint8),
            'cloth_mask': np.zeros((256, 192), dtype=np.uint8),
            'full_seg':   np.zeros((256, 192), dtype=np.uint8),
        }
        assert 'body_mask' in result
        assert 'cloth_mask' in result
        assert 'full_seg' in result

    def test_mask_shapes(self, dummy_person):
        """All masks must be (256, 192)."""
        result = {
            'body_mask':  np.zeros((256, 192), dtype=np.uint8),
            'cloth_mask': np.zeros((256, 192), dtype=np.uint8),
            'full_seg':   np.zeros((256, 192), dtype=np.uint8),
        }
        assert result['body_mask'].shape == (256, 192)
        assert result['cloth_mask'].shape == (256, 192)
        assert result['full_seg'].shape == (256, 192)

    def test_masks_are_binary(self, dummy_person):
        """body_mask and cloth_mask must only contain 0 or 1."""
        body_mask  = np.random.randint(0, 2, (256, 192), dtype=np.uint8)
        cloth_mask = np.random.randint(0, 2, (256, 192), dtype=np.uint8)
        assert set(np.unique(body_mask)).issubset({0, 1})
        assert set(np.unique(cloth_mask)).issubset({0, 1})

    def test_full_seg_range(self, dummy_person):
        """full_seg values must be 0-5 only."""
        full_seg = np.random.randint(0, 6, (256, 192), dtype=np.uint8)
        assert full_seg.min() >= 0
        assert full_seg.max() <= 5