import numpy as np
import pytest
from src.pipeline import TryOnPipeline


class TestTryOnPipeline:

    @pytest.fixture
    def pipeline(self):
        return TryOnPipeline(config={})

    def test_pipeline_init(self, pipeline):
        assert pipeline.pose is not None
        assert pipeline.seg is not None
        assert pipeline.warp is not None
        assert pipeline.synth is not None

    def test_pipeline_run(self, pipeline):
        result = pipeline.run(
            person_img_path="data/samples/persons/test_image1.jpg",
            garment_img_path="data/samples/garments/000010_1.jpg"
        )
        assert isinstance(result, np.ndarray)
        assert result.shape == (256, 192, 3)
        assert result.dtype == np.uint8
