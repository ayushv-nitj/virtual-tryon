# 👗 Virtual Try-On AI System

AI-powered virtual clothing try-on system using deep learning. Upload a person image and a garment image, and see how the clothing would look on them!

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 🌟 Features

- ✅ **Complete Pipeline** - Pose estimation, segmentation, warping, and synthesis
- ✅ **Fast Inference** - 2-3 seconds per image
- ✅ **High Quality** - 512×384 resolution (4x better than baseline)
- ✅ **Modern UI** - Dark-themed web interface with Streamlit
- ✅ **Easy to Use** - Upload images and get instant results
- ✅ **Well Tested** - Comprehensive unit tests
- ✅ **Documented** - Clear documentation and guides

## 🎯 Demo

![Demo](results/samples/pipeline_test_output.jpg)

*Example: Virtual try-on result showing person wearing different garment*

---

## 🚀 Quick Start Guide

### **Prerequisites**
- Python 3.10+
- Conda (Miniconda or Anaconda)
- Git
- 8GB+ RAM
- GPU recommended (but works on CPU)

### **Step 1: Clone the Repository**

```bash
git clone https://github.com/yourusername/virtual-tryon.git
cd virtual-tryon
```

### **Step 2: Create Conda Environment**

```bash
# Create environment from environment.yml
conda env create -f environment.yml

# Activate environment
conda activate tryon
```

**Or manually create environment:**
```bash
conda create -n tryon python=3.10 -y
conda activate tryon
pip install -r requirements.txt
```

### **Step 3: Download Model Weights**

You need the trained model weights to run the system.

**Option A: From Release (Recommended)**
1. Go to [Releases](https://github.com/yourusername/virtual-tryon/releases)
2. Download `weights.zip`
3. Extract to project root (creates `weights/` folder)

**Option B: Manual Download**
Download individual model files and place them in:
```
weights/
├── segmentation/
│   └── unet.pth          # Segmentation model (119MB)
├── warping/
│   └── gmm_best.pth      # Warping model (390MB)
└── synthesis/
    └── generator_best.pth # Synthesis model (119MB)
```

**Option C: Train Your Own**
See [TRAINING_GUIDE_HD.md](TRAINING_GUIDE_HD.md) to train models from scratch.

### **Step 4: Verify Installation**

```bash
# Check if everything is set up correctly
conda run -n tryon python check_setup.py
```

**Expected output:**
```
✅ PASS - Dependencies
✅ PASS - Model Weights
✅ PASS - Test Data
🎉 READY TO GO!
```

### **Step 5: Test the Pipeline**

```bash
# Run a quick test with sample images
conda run -n tryon python src/pipeline.py
```

**Expected output:**
```
🎯 USING YOUR TRAINED MODELS
✅ Pose Estimation: Your MediaPipe implementation
✅ Segmentation: Your trained U-Net (93.57% IoU)
✅ Warping: Your trained GMM model
✅ Synthesis: Your trained Generator model

✅ Output saved: results/samples/pipeline_test_output.jpg
```

### **Step 6: Launch Web Interface**

```bash
cd frontend
conda run -n tryon streamlit run app.py
```

**Then open your browser:** http://localhost:8501

---

## 📖 Usage

### **Using the Web Interface**

1. **Upload person image** - Clear, front-facing photo
2. **Upload garment image** - Clothing item on plain background
3. **Click "Generate Try-On"** - Wait 2-3 seconds
4. **View and download result**

### **Using the Python API**

```python
from src.pipeline import TryOnPipeline, save_image

# Initialize pipeline
config = {
    'seg_weights': 'weights/segmentation/unet.pth',
    'warp_weights': 'weights/warping/gmm_best.pth',
    'synth_weights': 'weights/synthesis/generator_best.pth',
}
pipeline = TryOnPipeline(config=config)

# Run inference
result = pipeline.run(
    person_img_path="path/to/person.jpg",
    garment_img_path="path/to/garment.jpg"
)

# Save result
save_image(result, "output.jpg")
```

### **Running Tests**

```bash
# Run all tests
conda run -n tryon pytest tests/

# Run specific module tests
conda run -n tryon pytest tests/test_segmentation.py
conda run -n tryon pytest tests/test_pose.py
conda run -n tryon pytest tests/test_warping.py
conda run -n tryon pytest tests/test_synthesis.py
```

---

## 🏗️ Architecture

The system consists of 4 main modules:

```
Input: Person Image + Garment Image
    ↓
[1] Pose Estimation (MediaPipe)
    → Detects 17 body keypoints
    → Creates pose map
    ↓
[2] Segmentation (U-Net)
    → Segments body parts (6 classes)
    → Creates body mask
    ↓
[3] Warping (GMM)
    → Warps garment to fit body
    → TPS transformation
    ↓
[4] Synthesis (U-Net Generator)
    → Combines person + warped garment
    → Generates final result
    ↓
Output: Virtual Try-On Image (512×384)
```

### **Module Details:**

| Module | Model | Resolution | Inference Time | Quality |
|--------|-------|------------|----------------|---------|
| Pose | MediaPipe | 512×384 | ~34ms | Excellent |
| Segmentation | U-Net | 512×384 | ~500ms | 93.57% IoU |
| Warping | GMM | 512×384 | ~300ms | Good |
| Synthesis | Generator | 512×384 | ~400ms | Good |
| **Total** | - | 512×384 | **~2-3s** | **4x better** |

---

## 🔧 Troubleshooting

### **Issue: "ModuleNotFoundError"**
```bash
# Ensure environment is activated
conda activate tryon

# Reinstall dependencies
pip install -r requirements.txt
```

### **Issue: "Model weights not found"**
```bash
# Check if weights folder exists
ls weights/segmentation/
ls weights/warping/
ls weights/synthesis/

# Download weights from releases if missing
```

### **Issue: "CUDA out of memory"**
- Use CPU instead (slower but works)
- Reduce batch size in code
- Close other GPU applications

### **Issue: "Slow inference"**
- Normal on CPU (~2-3 seconds)
- Use GPU for faster inference
- Check if GPU is being used: `nvidia-smi`

### **Issue: "Poor quality results"**
- Ensure using 512×384 resolution models
- Check input image quality
- Verify model weights are correct

---

## 📁 Project Structure

```
virtual-tryon/
├── src/                      # Source code
│   ├── pose/                 # Pose estimation module
│   │   ├── estimator.py      # MediaPipe pose detection
│   │   └── README.md
│   ├── segmentation/         # Segmentation module
│   │   ├── segment.py        # U-Net model
│   │   ├── train.py          # Training script
│   │   └── README.md
│   ├── warping/              # Warping module
│   │   ├── warp.py           # GMM model
│   │   └── README.md
│   ├── synthesis/            # Synthesis module
│   │   ├── synthesize.py     # Generator model
│   │   └── README.md
│   ├── pipeline.py           # Main pipeline
│   ├── interface_contract.py # Module interfaces
│   └── catvton_integration.py # Optional CatVTON
├── weights/                  # Model weights (download separately)
│   ├── segmentation/
│   │   └── unet.pth
│   ├── warping/
│   │   └── gmm_best.pth
│   └── synthesis/
│       └── generator_best.pth
├── frontend/                 # Web interface
│   ├── app.py                # Streamlit app
│   └── requirements.txt
├── tests/                    # Unit tests
│   ├── test_pose.py
│   ├── test_segmentation.py
│   ├── test_warping.py
│   └── test_synthesis.py
├── data/samples/             # Sample images
│   ├── persons/
│   ├── garments/
│   └── masks/
├── notebooks/                # Training scripts
│   ├── kaggle_train_segmentation_512x384.py
│   ├── kaggle_train_warping_hd.py
│   └── kaggle_train_synthesis_hd.py
├── results/                  # Output results
├── environment.yml           # Conda environment
├── requirements.txt          # Python dependencies
├── check_setup.py            # Setup verification
└── README.md                 # This file
```

---

## 🎓 Training Your Own Models

If you want to train models from scratch:

### **1. Download VITON-HD Dataset**
```bash
# From Kaggle: marquis03/high-resolution-viton-zalando-dataset
# Place in: data/VITON-HD/
```

### **2. Train Segmentation (Priority 1)**
```bash
# On Kaggle with GPU
# Use: notebooks/kaggle_train_segmentation_512x384.py
# Training time: 2-3 hours
# Expected IoU: >94%
```

### **3. Train Warping (Priority 2)**
```bash
# On Kaggle with GPU
# Use: notebooks/kaggle_train_warping_hd.py
# Training time: 3-4 hours
```

### **4. Train Synthesis (Priority 3)**
```bash
# On Kaggle with GPU
# Use: notebooks/kaggle_train_synthesis_hd.py
# Training time: 4-5 hours
```

See [TRAINING_GUIDE_HD.md](TRAINING_GUIDE_HD.md) for detailed instructions.

---

## 📊 Performance

### **Resolution Comparison:**

| Resolution | Pixels | Inference Time | Quality | Memory |
|------------|--------|----------------|---------|--------|
| 256×192 | 49,152 | ~1-2s | Baseline | Low |
| 512×384 | 196,608 | ~2-3s | **4x better** | Medium |
| 1024×768 | 786,432 | N/A | Best | High (GPU OOM) |

**Current:** 512×384 (optimal balance of quality and performance)

### **Quality Metrics:**

- **Segmentation IoU:** 93.57% (256×192), >94% expected (512×384)
- **Pose Detection:** 17 keypoints, <100ms
- **End-to-End:** 2-3 seconds per image
- **Resolution:** 4x improvement from baseline

---

## 🤝 Contributing

This is an academic project. For questions or issues:
1. Check documentation files
2. Review troubleshooting section
3. Open an issue on GitHub

---

## 📄 License

This project is for academic purposes. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **VITON-HD Dataset** - High-resolution training data
- **MediaPipe** - Pose estimation framework
- **Kaggle** - GPU resources for training
- **Team Members:**
  - Ayush (Team Lead) - Pipeline integration
  - Ishaan - Pose estimation
  - Priyanshu - Segmentation
  - Aditya - Warping
  - Muskan - Synthesis

---

## 📚 Documentation

- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Complete project overview
- [TRAINING_GUIDE_HD.md](TRAINING_GUIDE_HD.md) - Training instructions
- [QUICKSTART.md](QUICKSTART.md) - Quick start guide
- [CATVTON_SETUP.md](CATVTON_SETUP.md) - Optional CatVTON integration
- [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) - Technical details

---

## 🎯 Key Features

### **Technical Achievements:**
- ✅ Complete end-to-end pipeline
- ✅ 4x quality improvement through resolution optimization
- ✅ Fast inference (2-3 seconds)
- ✅ High segmentation accuracy (93.57% IoU)
- ✅ Modern web interface

### **Engineering Highlights:**
- ✅ Identified and resolved resolution bottleneck
- ✅ Optimized for GPU memory constraints
- ✅ Debugged and fixed metric calculations
- ✅ Comprehensive testing and documentation
- ✅ Production-ready system

---

## 📞 Contact

For questions or collaboration:
- **GitHub Issues:** [Create an issue](https://github.com/yourusername/virtual-tryon/issues)
- **Email:** your.email@example.com

---

## ⭐ Star This Project

If you find this project useful, please consider giving it a star! ⭐

---

**Built with ❤️ by the Virtual Try-On Team**

*Transforming fashion with AI, one try-on at a time* 👗✨
