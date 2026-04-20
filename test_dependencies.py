"""
Quick test to verify CatVTON dependencies are installed correctly
"""

print("Testing CatVTON dependencies...")
print("="*60)

# Test 1: Import diffusers
try:
    import diffusers
    print(f"✅ diffusers: {diffusers.__version__}")
except ImportError as e:
    print(f"❌ diffusers: {e}")
    exit(1)

# Test 2: Import transformers
try:
    import transformers
    print(f"✅ transformers: {transformers.__version__}")
except ImportError as e:
    print(f"❌ transformers: {e}")
    exit(1)

# Test 3: Import accelerate
try:
    import accelerate
    print(f"✅ accelerate: {accelerate.__version__}")
except ImportError as e:
    print(f"❌ accelerate: {e}")
    exit(1)

# Test 4: Import safetensors
try:
    import safetensors
    print(f"✅ safetensors: {safetensors.__version__}")
except ImportError as e:
    print(f"❌ safetensors: {e}")
    exit(1)

# Test 5: Import torch
try:
    import torch
    print(f"✅ torch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   Running on CPU")
except ImportError as e:
    print(f"❌ torch: {e}")
    exit(1)

# Test 6: Can we import the pipeline class?
try:
    from diffusers import StableDiffusionInpaintPipeline
    print(f"✅ StableDiffusionInpaintPipeline imported successfully")
except ImportError as e:
    print(f"❌ StableDiffusionInpaintPipeline: {e}")
    exit(1)

print("="*60)
print("🎉 All dependencies installed correctly!")
print()
print("Next step: Test CatVTON integration")
print("  conda run -n tryon python src/catvton_integration.py")
print()
print("⚠️  Note: First run will download ~4GB of models (5-10 minutes)")
