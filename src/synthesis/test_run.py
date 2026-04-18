import numpy as np
import cv2
import time
from src.synthesis.synthesize import Synthesizer
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# SYNTHESIS MODULE TEST
# Owner: Muskan
# Tests the image synthesis functionality
# ============================================================


def load_test_image(path: str) -> np.ndarray:
    """Load and resize test image."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.resize(img, (IMAGE_W, IMAGE_H))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def create_dummy_pose_map() -> np.ndarray:
    """Create dummy pose map for testing."""
    pose_map = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
    # Add some keypoint circles
    cv2.circle(pose_map, (96, 80), 4, (255, 255, 255), -1)   # center top
    cv2.circle(pose_map, (60, 80), 4, (255, 255, 255), -1)   # left shoulder
    cv2.circle(pose_map, (132, 80), 4, (255, 255, 255), -1)  # right shoulder
    cv2.circle(pose_map, (70, 160), 4, (255, 255, 255), -1)  # left hip
    cv2.circle(pose_map, (122, 160), 4, (255, 255, 255), -1) # right hip
    return pose_map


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
    print("Testing Image Synthesis Module...")
    
    # Test with and without weights
    for weights_path in [None, 'weights/synthesis/generator_best.pth']:
        print(f"\n--- Testing with weights: {weights_path} ---")
        
        try:
            synth = Synthesizer(weights_path)
            
            # Test on sample images
            person_paths = [
                "data/samples/persons/test_image1.jpg",
                "data/samples/persons/test_image2.jpg",
                "data/samples/persons/test_image3.jpg"
            ]
            
            garment_paths = [
                "data/samples/garments/000010_1.jpg",
                "data/samples/garments/000028_1.jpg",
                "data/samples/garments/000038_1.jpg"
            ]
            
            total_time = 0
            num_tests = 0
            
            for i, (person_path, garment_path) in enumerate(zip(person_paths, garment_paths)):
                try:
                    # Load inputs
                    person = load_test_image(person_path)
                    warped_cloth = load_test_image(garment_path)  # Using garment as proxy
                    pose_map = create_dummy_pose_map()
                    body_mask = create_dummy_body_mask()
                    
                    # Time the inference
                    start_time = time.time()
                    result = synth.predict(person, warped_cloth, pose_map, body_mask)
                    inference_time = (time.time() - start_time) * 1000
                    
                    total_time += inference_time
                    num_tests += 1
                    
                    # Validate output
                    assert 'try_on_image' in result
                    assert result['try_on_image'].shape == (IMAGE_H, IMAGE_W, 3)
                    assert result['try_on_image'].dtype == np.uint8
                    
                    # Check value range
                    assert result['try_on_image'].min() >= 0
                    assert result['try_on_image'].max() <= 255
                    
                    # Save result
                    weights_suffix = "_trained" if weights_path else "_stub"
                    save_result(result['try_on_image'],
                               f"results/samples/tryon_result_{i+1}{weights_suffix}.jpg")
                    
                    print(f"  Test {i+1}: {inference_time:.1f}ms ✅")
                    
                except FileNotFoundError:
                    print(f"  Test {i+1}: File not found, skipping")
                    continue
            
            if num_tests > 0:
                avg_time = total_time / num_tests
                print(f"\nAverage inference time: {avg_time:.1f}ms")
                
                # Performance check
                if avg_time < 1000:  # Target: <1000ms for synthesis
                    print("Performance: ✅ GOOD")
                else:
                    print("Performance: ⚠️  SLOW")
            
        except Exception as e:
            print(f"Error with weights {weights_path}: {e}")
    
    print("\n=== Synthesis Module Test Complete ===")


if __name__ == "__main__":
    main()