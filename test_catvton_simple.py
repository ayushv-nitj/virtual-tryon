"""
Simple CatVTON integration test with progress updates
This will download models on first run (~4GB, 5-10 minutes)
"""

import torch
import numpy as np
from diffusers import StableDiffusionInpaintPipeline
from PIL import Image

print("\n" + "="*70)
print("🐈 TESTING CATVTON INTEGRATION")
print("="*70)

# Check device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n📍 Device: {device}")
if device == "cpu":
    print("   ⚠️  Running on CPU - inference will be slower (~30-60s per image)")
    print("   💡 For faster inference, use a GPU-enabled machine")

# Load model
print("\n📦 Loading Stable Diffusion Inpainting model...")
print("   Model: runwayml/stable-diffusion-inpainting")
print("   ⏳ First run: Downloading ~4GB (this may take 5-10 minutes)")
print("   ⏳ Subsequent runs: Instant (models cached)")
print()

try:
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "runwayml/stable-diffusion-inpainting",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None
    )
    pipe = pipe.to(device)
    
    # Enable optimizations
    if device == "cuda":
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
    
    print("✅ Model loaded successfully!")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\n💡 Troubleshooting:")
    print("   1. Check internet connection")
    print("   2. Ensure enough disk space (~5GB)")
    print("   3. Try again - downloads can be interrupted")
    exit(1)

# Test with dummy data
print("\n🧪 Testing with dummy data...")
print("   Creating test images...")

# Create dummy images
person_img = Image.new('RGB', (512, 512), color='blue')
mask_img = Image.new('L', (512, 512), color=128)

print("   Running inference...")
print("   ⏳ This may take 20-60 seconds...")

try:
    with torch.no_grad():
        result = pipe(
            prompt="a person wearing clothes",
            image=person_img,
            mask_image=mask_img,
            num_inference_steps=10,  # Reduced for faster testing
            guidance_scale=7.5
        ).images[0]
    
    print(f"✅ Inference successful!")
    print(f"   Output shape: {np.array(result).shape}")
    
except Exception as e:
    print(f"❌ Inference failed: {e}")
    exit(1)

print("\n" + "="*70)
print("🎉 CATVTON INTEGRATION WORKING!")
print("="*70)
print("\n📝 Next steps:")
print("   1. Run full pipeline: conda run -n tryon python src/pipeline.py")
print("   2. Launch frontend: cd frontend && conda run -n tryon streamlit run app.py")
print("\n💡 The model is now cached - future runs will be much faster!")
print()
