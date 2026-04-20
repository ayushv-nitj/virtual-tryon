"""
Quick setup verification script for Virtual Try-On with CatVTON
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
        'diffusers': 'Diffusers (CatVTON)',
        'transformers': 'Transformers (CatVTON)',
        'accelerate': 'Accelerate (CatVTON)',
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
        print("\n💡 To install CatVTON dependencies:")
        print("   conda run -n tryon python -m pip install diffusers transformers accelerate")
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
        'Warping (Old - Not Used)': 'weights/warping/gmm_best.pth',
        'Synthesis (Old - Not Used)': 'weights/synthesis/generator_best.pth',
    }
    
    for name, path in weights.items():
        if os.path.exists(path):
            size_mb = os.path.getsize(path) / (1024 * 1024)
            print(f"✅ {name}: {size_mb:.1f} MB")
        else:
            if 'Your Model' in name:
                print(f"❌ {name}: NOT FOUND")
            else:
                print(f"⚠️  {name}: Not found (OK - using CatVTON)")
    
    # Check if segmentation model exists
    if os.path.exists('weights/segmentation/unet.pth'):
        print("\n✅ Your trained segmentation model is ready!")
        return True
    else:
        print("\n❌ Segmentation model missing!")
        print("   Expected: weights/segmentation/unet.pth")
        return False

def check_catvton():
    """Check if CatVTON integration is working."""
    print("\n" + "="*60)
    print("🐈 CHECKING CATVTON INTEGRATION")
    print("="*60)
    
    try:
        from src.catvton_integration import CatVTONWarper, CatVTONSynthesizer
        print("✅ CatVTON integration code found")
        
        # Try to import diffusers
        import diffusers
        print(f"✅ Diffusers version: {diffusers.__version__}")
        
        import transformers
        print(f"✅ Transformers version: {transformers.__version__}")
        
        print("\n✅ CatVTON is ready!")
        print("   Note: Models will download (~2GB) on first run")
        return True
        
    except ImportError as e:
        print(f"❌ CatVTON not ready: {e}")
        print("\n💡 Install CatVTON dependencies:")
        print("   install_catvton.bat")
        print("   OR")
        print("   conda run -n tryon python -m pip install diffusers transformers accelerate")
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
            print("\n💡 CatVTON will use GPU for fast inference!")
            return True
        else:
            print("⚠️  CUDA not available - will use CPU")
            print("   CatVTON will be slower on CPU (~30-60s per image)")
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
        'CatVTON': check_catvton(),
        'Test Data': check_test_data(),
        'GPU/CUDA': check_cuda(),
    }
    
    print("\n" + "="*70)
    print("📊 SUMMARY")
    print("="*70)
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status} - {check}")
    
    critical_checks = ['Dependencies', 'Model Weights', 'CatVTON']
    critical_passed = all(results[check] for check in critical_checks)
    
    print("\n" + "="*70)
    if critical_passed:
        print("🎉 READY TO GO!")
        print("="*70)
        print("\n📝 Next steps:")
        print("   1. Test pipeline: conda run -n tryon python src/pipeline.py")
        print("   2. Launch frontend: cd frontend && conda run -n tryon streamlit run app.py")
        print("\n💡 See QUICKSTART.md for detailed instructions")
    else:
        print("⚠️  SETUP INCOMPLETE")
        print("="*70)
        print("\n📝 Required actions:")
        if not results['Dependencies']:
            print("   1. Install missing dependencies")
        if not results['CatVTON']:
            print("   2. Install CatVTON: install_catvton.bat")
        if not results['Model Weights']:
            print("   3. Ensure segmentation model exists: weights/segmentation/unet.pth")
        print("\n💡 See CATVTON_SETUP.md for help")
    
    print("\n")

if __name__ == "__main__":
    main()
