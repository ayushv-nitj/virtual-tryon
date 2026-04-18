import numpy as np
import cv2
import time
from src.warping.warp import GarmentWarper
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# WARPING MODULE TEST
# Owner: Aditya
# Tests the garment warping functionality
# ============================================================


def load_test_image(path: str) -> np.ndarray:
    """Load and resize test image."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.resize(img, (IMAGE_W, IMAGE_H))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def create_dummy_keypoints() -> np.ndarray:
    """Create dummy keypoints for testing."""
    keypoints = np.zeros((17, 3), dtype=np.float32)
    # Add some basic keypoints (shoulders, hips, etc.)
    keypoints[5] = [60, 80, 0.9]   # left shoulder
    keypoints[6] = [132, 80, 0.9]  # right shoulder  
    keypoints[11] = [70, 160, 0.9] # left hip
    keypoints[12] = [122, 160, 0.9] # right hip
    return keypoints


def create_dummy_body_mask() -> np.ndarray:
    """Create dummy body mask for testing."""
    mask = np.zeros((IMAGE_H, IMAGE_W), dtype=np.uint8)
    # Create a simple body-shaped mask
    cv2.ellipse(mask, (IMAGE_W//2, IMAGE_H//3), (40, 60), 0, 0, 360, 1, -1)  # torso
    cv2.ellipse(mask, (IMAGE_W//2, 2*IMAGE_H//3), (35, 80), 0, 0, 360, 1, -1)  # lower body
    return mask


def save_result(image: np.ndarray, path: str):
    """Save RGB image to disk."""
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


def main():
    print("Testing Garment Warping Module...")
    
    # Test with and without weights
    for weights_path in [None, 'weights/warping/gmm_best.pth']:
        print(f"\n--- Testing with weights: {weights_path} ---")
        
        try:
            warper = GarmentWarper(weights_path)
            
            # Test on sample images
            garment_paths = [
                "data/samples/garments/000010_1.jpg",
                "data/samples/garments/000028_1.jpg", 
                "data/samples/garments/000038_1.jpg"
            ]
            
            total_time = 0
            num_tests = 0
            
            for i, garment_path in enumerate(garment_paths):
                try:
                    # Load garment
                    garment = load_test_image(garment_path)
                    
                    # Create test inputs
                    keypoints = create_dummy_keypoints()
                    body_mask = create_dummy_body_mask()
                    
                    # Time the inference
                    start_time = time.time()
                    result = warper.predict(garment, body_mask, keypoints)
                    inference_time = (time.time() - start_time) * 1000
                    
                    total_time += inference_time
                    num_tests += 1
                    
                    # Validate outputs
                    assert 'warped_cloth' in result
                    assert 'warp_mask' in result
                    assert result['warped_cloth'].shape == (IMAGE_H, IMAGE_W, 3)
                    assert result['warp_mask'].shape == (IMAGE_H, IMAGE_W)
                    assert result['warped_cloth'].dtype == np.uint8
                    assert result['warp_mask'].dtype == np.uint8
                    
                    # Check mask is binary
                    unique_vals = np.unique(result['warp_mask'])
                    assert len(unique_vals) <= 2
                    assert all(val in [0, 1] for val in unique_vals)
                    
                    # Save results
                    weights_suffix = "_trained" if weights_path else "_stub"
                    save_result(result['warped_cloth'], 
                               f"results/samples/warped_cloth_{i+1}{weights_suffix}.jpg")
                    save_result(result['warp_mask'] * 255, 
                               f"results/samples/warp_mask_{i+1}{weights_suffix}.jpg")
                    
                    print(f"  Garment {i+1}: {inference_time:.1f}ms ✅")
                    
                except FileNotFoundError:
                    print(f"  Garment {i+1}: File not found, skipping")
                    continue
            
            if num_tests > 0:
                avg_time = total_time / num_tests
                print(f"\nAverage inference time: {avg_time:.1f}ms")
                
                # Performance check
                if avg_time < 500:  # Target: <500ms for warping
                    print("Performance: ✅ GOOD")
                else:
                    print("Performance: ⚠️  SLOW")
            
        except Exception as e:
            print(f"Error with weights {weights_path}: {e}")
    
    print("\n=== Warping Module Test Complete ===")


if __name__ == "__main__":
    main()