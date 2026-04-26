"""
Quick setup verification script for Virtual Try-On System
Run this to check if everything is ready to go!
"""

import sys
import os

def check_dependencies():
    """Check if all required packages are installed."""
    print("\n" + "="*60)
    print("📦 CHECKING DEPENDENCIES")
    print("="*60)
    
    required = {
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow',
        'mediapipe': 'MediaPipe',
    }
    
    missing = []
    for package, name in required.items():
        try:
            if package == 'cv2':
                import cv2
            else:
                __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - NOT INSTALLED")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\n💡 To install dependencies:")
        print("   conda run -n tryon pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies installed!")
        return True

def check_weights():
    """Check if trained model weights exist."""
    print("\n" + "="*60)
    print("⚖️  CHECKING MODEL WEIGHTS")
    print("="*60)
    
    weights = {
        'Segmentation (Your Model)': 'weights/segmentation/unet.pth',
        'Warping (Your Model)': 'weights/warping/gmm_best.pth',
        'Synthesis (Your Model)': 'weights/synthesis/generator_best.pth',
    }
    
    all_exist = True
    for name, path in weights.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"✅ {name}: {size_mb:.1f} MB")
        else:
            print(f"❌ {name}: NOT FOUND")
            all_exist = False
    
    if all_exist:
        print("\n✅ All trained models are ready!")
        return True
    else:
        print("\n⚠️  Some model weights are missing!")
        print("   Expected locations:")
        print("   - weights/segmentation/unet.pth")
        print("   - weights/warping/gmm_best.pth")
        print("   - weights/synthesis/generator_best.pth")
        print("\n💡 Either download from releases or train your own models")
        return False

def check_test_data():
    """Check if test images exist."""
    print("\n" + "="*60)
    print("🖼️  CHECKING TEST DATA")
    print("="*60)
    
    test_files = [
        'data/samples/persons/test_image1.jpg',
        'data/samples/garments/000010_1.jpg',
    ]
    
    all_exist = True
    for path in test_files:
        if os.path.exists(path):
            print(f"✅ {path}")
        else:
            print(f"❌ {path} - NOT FOUND")
            all_exist = False
    
    if all_exist:
        print("\n✅ Test images ready!")
        return True
    else:
        print("\n⚠️  Some test images missing")
        return False

def check_cuda():
    """Check CUDA availability."""
    print("\n" + "="*60)
    print("🎮 CHECKING GPU/CUDA")
    print("="*60)
    
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available")
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA version: {torch.version.cuda}")
            print("\n💡 GPU will be used for fast inference!")
            return True
        else:
            print("⚠️  CUDA not available - will use CPU")
            print("   Inference will be slower on CPU")
            print("\n💡 For faster inference, use a GPU-enabled machine")
            return False
    except:
        print("❌ Could not check CUDA")
        return False

def main():
    """Run all checks."""
    print("\n" + "="*70)
    print("🔍 VIRTUAL TRY-ON SETUP VERIFICATION")
    print("="*70)
    
    results = {
        'Dependencies': check_dependencies(),
        'Model Weights': check_weights(),
        'Test Data': check_test_data(),
        'GPU/CUDA': check_cuda(),
    }
    
    print("\n" + "="*70)
    print("📊 SUMMARY")
    print("="*70)
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {check}")
    
    critical_checks = ['Dependencies', 'Model Weights']
    critical_passed = all(results[check] for check in critical_checks)
    
    print("\n" + "="*70)
    if critical_passed:
        print("🎉 READY TO GO!")
        print("="*70)
        print("\n📝 Next steps:")
        print("   1. Test pipeline: conda run -n tryon python src/pipeline.py")
        print("   2. Launch frontend: cd frontend && conda run -n tryon streamlit run app.py")
        print("\n💡 See README.md for detailed instructions")
    else:
        print("⚠️  SETUP INCOMPLETE")
        print("="*70)
        print("\n📝 Required actions:")
        if not results['Dependencies']:
            print("   1. Install missing dependencies: pip install -r requirements.txt")
        if not results['Model Weights']:
            print("   2. Download model weights or train your own models")
        print("\n💡 See README.md for help")
    
    print("\n")

if __name__ == "__main__":
    main()
