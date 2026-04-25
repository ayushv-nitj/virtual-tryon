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
        Initialize the virtual try-on pipeline.
        
        Args:
            config (dict): Configuration dictionary with keys:
                - 'pose_weights': Path to pose model weights (optional, MediaPipe doesn't need weights)
                - 'seg_weights': Path to segmentation model weights
                - 'warp_weights': Path to warping model weights
                - 'synth_weights': Path to synthesis model weights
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
    # Use your trained models for faster inference
    config = {
        'seg_weights': 'weights/segmentation/unet.pth',  # ✅ Your trained model (93.57% IoU)
        'warp_weights': 'weights/warping/gmm_best.pth',  # ✅ Your trained warping model
        'synth_weights': 'weights/synthesis/generator_best.pth',  # ✅ Your trained synthesis model
    }
    
    print("\n" + "="*60)
    print("🎯 USING YOUR TRAINED MODELS")
    print("="*60)
    print("✅ Pose Estimation: Your MediaPipe implementation")
    print("✅ Segmentation: Your trained U-Net (93.57% IoU)")
    print("✅ Warping: Your trained GMM model")
    print("✅ Synthesis: Your trained Generator model")
    print("⚡ Fast inference: ~1-2 seconds total")
    print("="*60 + "\n")
    
    pipeline = TryOnPipeline(config=config)
    result = pipeline.run(
        person_img_path="data/samples/persons/test_image1.jpg",
        garment_img_path="data/samples/garments/000010_1.jpg"
    )
    save_image(result, "results/samples/pipeline_test_output.jpg")
    print(f"\n✅ Output saved: results/samples/pipeline_test_output.jpg")
    print(f"📊 Shape: {result.shape}")
    print("⚡ Fast inference completed!")

