import numpy as np
import cv2
from src.interface_contract import IMAGE_H, IMAGE_W
from src.pose.estimator import PoseEstimator
from src.segmentation.segment import Segmenter
from src.warping.warp import GarmentWarper
from src.synthesis.synthesize import Synthesizer

# ============================================================
# VIRTUAL TRY-ON — MAIN PIPELINE
# Owner: Ayush (Team Lead)
# ============================================================


def load_image(path: str) -> np.ndarray:
    """Load and resize image to standard (H, W, 3) RGB."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.resize(img, (IMAGE_W, IMAGE_H))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(image: np.ndarray, path: str):
    """Save RGB image to disk."""
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


class TryOnPipeline:
    def __init__(self, config: dict):
        """
        config keys (all optional — pass None to use stub/no weights):
            'pose_weights', 'seg_weights', 'warp_weights', 'synth_weights'
        """
        self.pose  = PoseEstimator()
        self.seg   = Segmenter(config.get('seg_weights'))
        self.warp  = GarmentWarper(config.get('warp_weights'))
        self.synth = Synthesizer(config.get('synth_weights'))
        print("Pipeline initialised. All modules connected.")

    def run(self, person_img_path: str, garment_img_path: str) -> np.ndarray:
        """
        Full end-to-end inference.
        Returns: try_on_image → np.ndarray (256, 192, 3) RGB uint8
        """
        person  = load_image(person_img_path)
        garment = load_image(garment_img_path)

        pose_out = self.pose.predict(person)
        seg_out  = self.seg.predict(person)
        warp_out = self.warp.predict(
            garment,
            seg_out['body_mask'],
            pose_out['keypoints']
        )
        result = self.synth.predict(
            person,
            warp_out['warped_cloth'],
            pose_out['pose_map'],
            seg_out['body_mask']
        )
        return result['try_on_image']


if __name__ == "__main__":
    config = {
        'seg_weights': 'weights/segmentation/unet.pth',
        'warp_weights': None,
        'synth_weights': None,
    }
    pipeline = TryOnPipeline(config=config)
    result = pipeline.run(
        person_img_path="data/samples/persons/test_image1.jpg",
        garment_img_path="data/samples/garments/000010_1.jpg"
    )
    save_image(result, "results/samples/pipeline_test_output.jpg")
    print(f"Output saved. Shape: {result.shape}")
