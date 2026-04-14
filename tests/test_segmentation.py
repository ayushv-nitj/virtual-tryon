import numpy as np
import pytest
from src.segmentation.segment import Segmenter, compute_iou
import torch


class TestSegmenter:

    @pytest.fixture
    def seg(self):
        return Segmenter()  # no weights — stub mode

    def test_output_keys(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        assert 'body_mask'  in result
        assert 'cloth_mask' in result
        assert 'full_seg'   in result

    def test_mask_shapes(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        assert result['body_mask'].shape  == (256, 192)
        assert result['cloth_mask'].shape == (256, 192)
        assert result['full_seg'].shape   == (256, 192)

    def test_masks_are_binary(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        assert set(np.unique(result['body_mask'])).issubset({0, 1})
        assert set(np.unique(result['cloth_mask'])).issubset({0, 1})

    def test_full_seg_range(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        assert result['full_seg'].min() >= 0
        assert result['full_seg'].max() <= 5

    def test_mask_dtype(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        assert result['body_mask'].dtype  == np.uint8
        assert result['cloth_mask'].dtype == np.uint8
        assert result['full_seg'].dtype   == np.uint8

    def test_wrong_input_shape_raises(self, seg):
        bad_input = np.zeros((128, 128, 3), dtype=np.uint8)
        with pytest.raises(AssertionError):
            seg.predict(bad_input)

    def test_visualise_output(self, seg, dummy_person):
        result = seg.predict(dummy_person)
        vis = seg.visualise(result['full_seg'])
        assert vis.shape == (256, 192, 3)
        assert vis.dtype == np.uint8


class TestComputeIoU:

    def test_perfect_prediction(self):
        pred   = torch.zeros(2, 256, 192, dtype=torch.long)
        target = torch.zeros(2, 256, 192, dtype=torch.long)
        assert compute_iou(pred, target) == 1.0

    def test_no_overlap(self):
        pred   = torch.zeros(1, 4, 4, dtype=torch.long)
        target = torch.ones(1, 4, 4, dtype=torch.long)
        iou = compute_iou(pred, target, num_classes=2)
        assert iou == 0.0

    def test_returns_float(self):
        pred   = torch.randint(0, 6, (1, 256, 192))
        target = torch.randint(0, 6, (1, 256, 192))
        iou = compute_iou(pred, target)
        assert isinstance(iou, float)
        assert 0.0 <= iou <= 1.0
