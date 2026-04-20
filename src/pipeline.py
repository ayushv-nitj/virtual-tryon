import numpy as np
import cv2
from src.interface_contract import IMAGE_H, IMAGE_W
from src.pose.estimator import PoseEstimator
from src.segmentation.segment import Segmenter
from src.warping.warp import GarmentWarper
from src.synthesis.synthesize import Synthesizer

# Try to import CatVTON integration
try:
    from src.catvton_integration import CatVTONSynthesizer, CatVTONWarper
    CATVTON_AVAILABLE = True
except ImportError:
    CATVTON_AVAILABLE = False
    print("[Pipeline] CatVTON integration not available")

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
            
        Special values:
            'synth_weights': 'catvton' - Use CatVTON for synthesis
            'warp_weights': 'catvton' - Use CatVTON for warping
        """
        self.pose  = PoseEstimator()
        self.seg   = Segmenter(config.get('seg_weights'))
        
        # Warping: Use CatVTON if specified
        warp_weights = config.get('warp_weights')
        if warp_weights == 'catvton' and CATVTON_AVAILABLE:
            self.warp = CatVTONWarper()
            print("[Pipeline] Using CatVTON for warping")
        else:
            self.warp = GarmentWarper(warp_weights)
        
        # Synthesis: Use CatVTON if specified
        synth_weights = config.get('synth_weights')
        if synth_weights == 'catvton' and CATVTON_AVAILABLE:
            self.synth = CatVTONSynthesizer()
            print("[Pipeline] Using CatVTON for synthesis")
        else:
            self.synth = Synthesizer(synth_weights)
        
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

