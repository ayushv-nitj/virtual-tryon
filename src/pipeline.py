import numpy as np
import cv2
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# VIRTUAL TRY-ON — MAIN PIPELINE
# Owner: Ayush (Team Lead)
# This file connects all 4 modules end-to-end.
# Do NOT modify module files — only edit this file for wiring.
# ============================================================

# Uncomment these as each module becomes ready:
# from src.pose.estimator import PoseEstimator
# from src.segmentation.segment import Segmenter
# from src.warping.warp import GarmentWarper
# from src.synthesis.synthesize import Synthesizer


def load_image(path: str) -> np.ndarray:
    """Load and resize image to standard (H, W, 3) RGB."""
    img = cv2.imread(path)
    img = cv2.resize(img, (IMAGE_W, IMAGE_H))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_image(image: np.ndarray, path: str):
    """Save RGB image to disk."""
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


class TryOnPipeline:
    def __init__(self, config: dict):
        """
        config = {
            'pose_weights':  'path/to/pose/weights',
            'seg_weights':   'path/to/seg/weights',
            'warp_weights':  'path/to/warp/weights',
            'synth_weights': 'path/to/synth/weights',
        }
        """
        # Initialise modules here as they become ready
        # self.pose  = PoseEstimator(config['pose_weights'])
        # self.seg   = Segmenter(config['seg_weights'])
        # self.warp  = GarmentWarper(config['warp_weights'])
        # self.synth = Synthesizer(config['synth_weights'])
        self.config = config
        print("Pipeline initialised. Modules: [PENDING]")

    def run(self, person_img_path: str, garment_img_path: str) -> np.ndarray:
        """
        Full end-to-end inference.
        Returns: try_on_image → np.ndarray (256, 192, 3) RGB
        """
        # Step 1 — Load inputs
        person  = load_image(person_img_path)
        garment = load_image(garment_img_path)

        # Step 2 — Pose estimation (uncomment when Person 1 is ready)
        # pose_out = self.pose.predict(person)

        # Step 3 — Segmentation (uncomment when Person 2 is ready)
        # seg_out = self.seg.predict(person)

        # Step 4 — Garment warping (uncomment when Person 3 is ready)
        # warp_out = self.warp.predict(
        #     garment,
        #     seg_out['body_mask'],
        #     pose_out['keypoints']
        # )

        # Step 5 — Synthesis (uncomment when Person 4 is ready)
        # result = self.synth.predict(
        #     person,
        #     warp_out['warped_cloth'],
        #     pose_out['pose_map'],
        #     seg_out['body_mask']
        # )
        # return result['try_on_image']

        # Placeholder until modules are ready
        print("Pipeline stub running — modules not yet connected.")
        return person  # returns person image unchanged for now


if __name__ == "__main__":
    pipeline = TryOnPipeline(config={})
    result = pipeline.run(
        person_img_path="data/samples/persons/test_image1.jpg",
        garment_img_path="data/samples/garments/000010_1.jpg"
    )
    save_image(result, "data/samples/pipeline_test_output.jpg")
    print(f"Output saved. Shape: {result.shape}")