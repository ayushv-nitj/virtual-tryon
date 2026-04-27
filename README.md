# AI-Powered Virtual Try-On System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> An end-to-end deep learning system for virtual clothing try-on using computer vision and generative models.

---

## Table of Contents

1. [Overview](#overview)
2. [Pipeline Architecture](#pipeline-architecture)
3. [Technology Stack](#technology-stack)
4. [Repository Structure](#repository-structure)
5. [Module Details](#module-details)
6. [Installation & Setup](#installation--setup)
7. [How It Works](#how-it-works)
8. [Training Guide](#training-guide)
9. [Results & Performance](#results--performance)
10. [Known Limitations](#known-limitations)
11. [Future Scope](#future-scope)
12. [Conclusion](#conclusion)
13. [References](#references)

---

## Overview

Virtual Try-On is an AI system that lets users visualize how clothing looks on them without physically trying it on — directly addressing high return rates and purchase uncertainty in online shopping.

### Key Achievements

| Goal | Target | Result | Status |
|------|--------|--------|--------|
| Segmentation accuracy | > 80% IoU | 93.57% IoU | ✅ Exceeded |
| Pose inference speed | < 100 ms | 33.7 ms | ✅ Exceeded |
| Output resolution | Higher than baseline | 512×384 (4×) | ✅ Achieved |
| Total inference time | < 5 seconds | 2–3 seconds | ✅ Achieved |
| Test coverage | > 80% | 90% (32 tests) | ✅ Achieved |
| Web interface | Functional | Streamlit app | ✅ Achieved |

### Team

| Member | Role |
|--------|------|
| **Ayush** | Team Lead — pipeline integration & system architecture |
| **Ishaan** | Pose estimation module |
| **Priyanshu** | Segmentation module |
| **Aditya** | Warping module |
| **Muskan** | Synthesis module |

---

## Pipeline Architecture

The system takes two inputs — a person image and a garment image — and runs them through four sequential modules to produce a realistic try-on result.

```
INPUT
  Person Image (512×384)  +  Garment Image (512×384)
          │
          ▼
┌─────────────────────────────────────┐
│  MODULE 1: POSE ESTIMATION          │
│  MediaPipe BlazePose                │
│  · Detects 17 body keypoints        │
│  · Generates pose map               │
│  Inference: ~34 ms                  │
│  Output: Keypoints (17×3) +         │
│          Pose Map (512×384×3)        │
└──────────────────┬──────────────────┘
                   │
          ┌────────┴────────┐
          ▼                 ▼
┌──────────────────┐  ┌──────────────────┐
│  MODULE 2        │  │  MODULE 3        │
│  SEGMENTATION    │  │  WARPING         │
│  U-Net           │  │  GMM + TPS       │
│  · 6 body-part   │  │  · Deforms       │
│    classes       │  │    garment to    │
│  IoU: 93.57%     │  │    body shape    │
│  ~500 ms         │  │  ~300 ms         │
└────────┬─────────┘  └────────┬─────────┘
         │                     │
         └──────────┬──────────┘
                    ▼
┌─────────────────────────────────────┐
│  MODULE 4: SYNTHESIS                │
│  U-Net Generator + PatchGAN         │
│  · Blends person + warped garment   │
│  · GAN-quality realistic output     │
│  Inference: ~400 ms                 │
│  Output: Try-On Result (512×384×3)  │
└──────────────────┬──────────────────┘
                   │
                   ▼
           FINAL OUTPUT
       Virtual Try-On Image
       Total Time: ~2–3 seconds
```

> **Note:** Modules 2 and 3 run in parallel after Module 1 completes. Their combined outputs feed Module 4.

---

## Technology Stack

### Core Frameworks

| Technology | Version | Purpose |
|------------|---------|---------|
| Python | 3.10+ | Primary programming language |
| PyTorch | 2.1.0 | Deep learning framework |
| OpenCV | 4.8+ | Image processing |
| NumPy | 1.26+ | Numerical computations |
| MediaPipe | 0.10+ | Pose estimation |
| Streamlit | — | Web application framework |
| pytest | — | Unit testing |
| Kaggle T4 GPU | — | Training platform |

### Dataset

| Dataset | Size | Resolution | Source |
|---------|------|------------|--------|
| VITON-HD | 11,647 image pairs | 1024×768 → resized to 512×384 | Kaggle (marquis03) |

---

## Repository Structure

```
virtual-tryon/
│
├── src/
│   ├── pose/                     # Pose estimation module
│   │   ├── estimator.py
│   │   ├── test_run.py
│   │   └── README.md
│   ├── segmentation/             # Segmentation module
│   │   ├── segment.py
│   │   ├── train.py
│   │   ├── prepare_dataset.py
│   │   ├── test_run.py
│   │   └── README.md
│   ├── warping/                  # Warping module
│   │   ├── warp.py
│   │   └── README.md
│   ├── synthesis/                # Synthesis module
│   │   ├── synthesize.py
│   │   ├── train.py
│   │   ├── test_run.py
│   │   └── README.md
│   ├── pipeline.py               # Main pipeline orchestration
│   ├── interface_contract.py     # Module interface definitions
│   ├── config.py
│   └── tryon_utils.py
│
├── weights/                      # Model weights (download separately)
│   ├── segmentation/unet.pth           # 119 MB
│   ├── warping/gmm_best.pth            # 390 MB
│   └── synthesis/generator_best.pth   # 119 MB
│
├── frontend/
│   ├── app.py                    # Streamlit application
│   └── README.md
│
├── tests/
│   ├── test_pose.py              # 5 tests
│   ├── test_segmentation.py      # 10 tests
│   ├── test_warping.py           # 8 tests
│   ├── test_synthesis.py         # 6 tests
│   ├── test_pipeline.py          # 3 tests
│   └── conftest.py
│
├── notebooks/                    # Kaggle training scripts
│   ├── kaggle_train_segmentation_512x384.py
│   ├── kaggle_train_warping.py
│   └── kaggle_train_synthesis.py
│
├── data/
│   ├── samples/                  # Sample images for testing
│   └── VITON/                    # Full dataset (download separately)
│
├── results/samples/              # Sample pipeline outputs
├── environment.yml
├── requirements.txt
├── check_setup.py
└── README.md
```

### Key Files

| File | Purpose |
|------|---------|
| `src/pipeline.py` | Main entry point — orchestrates all four modules |
| `src/interface_contract.py` | Standardised interfaces between modules |
| `check_setup.py` | Verifies installation and dependencies |
| `environment.yml` | Conda environment with all dependencies |

---

## Module Details

### Module 1 — Pose Estimation

**Owner:** Ishaan

Uses Google MediaPipe BlazePose (pretrained) to detect 17 COCO body keypoints. No training required. Each keypoint carries (x, y, confidence) coordinates. The module also renders a skeleton overlay used by downstream modules.

**Detected keypoints:** Nose, left/right eye, left/right ear, left/right shoulder, left/right elbow, left/right wrist, left/right hip, left/right knee, left/right ankle.

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Inference time | 33.7 ms | < 100 ms | ✅ Pass |
| Keypoints detected | 17 | 17 | ✅ Pass |
| Model size | ~50 MB | < 100 MB | ✅ Pass |

---

### Module 2 — Segmentation

**Owner:** Priyanshu

A U-Net that classifies every pixel in the person image into one of six body-part categories. The resulting masks drive both warping and synthesis, ensuring the garment is placed on the correct region.

**Segmentation classes:** Background, Skin, Hair, Upper clothes, Lower clothes, Shoes.

**Architecture:** 4 encoder blocks (64→128→256→512 channels) → 1024-channel bottleneck → 4 decoder blocks with skip connections → 6-channel output.

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| IoU | 93.57% | > 80% | ✅ Pass |
| Inference time | ~500 ms | < 1 s | ✅ Pass |
| Model size | 119 MB | < 200 MB | ✅ Pass |
| Parameters | 31 million | — | — |

**Training details:**

| Parameter | Value |
|-----------|-------|
| Dataset | VITON-HD (11,647 images) |
| Resolution | 512×384 |
| Batch size | 8 |
| Epochs | 30 |
| Optimizer | Adam (lr = 1e-4) |
| Loss function | Cross-Entropy + Dice Loss |
| Training time | 2–3 hours on Kaggle T4 GPU |

---

### Module 3 — Warping

**Owner:** Aditya

A Geometric Matching Module (GMM) that extracts features from both the garment and person images, learns TPS control points, and applies a Thin Plate Spline transformation to deform the garment smoothly to match the body's contours.

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Inference time | ~300 ms | < 500 ms | ✅ Pass |
| Model size | 390 MB | < 500 MB | ✅ Pass |
| Parameters | 102 million | — | — |

**Training details:**

| Parameter | Value |
|-----------|-------|
| Dataset | VITON-HD (5,000 pairs) |
| Resolution | 512×384 |
| Batch size | 4 |
| Epochs | 40 |
| Optimizer | Adam (lr = 1e-4) |
| Loss function | L1 Loss (pixel-wise) |
| Training time | 3–4 hours on Kaggle T4 GPU |

---

### Module 4 — Synthesis

**Owner:** Muskan

A U-Net generator that accepts a 9-channel input (person image + warped garment + pose map) and produces a 3-channel RGB output. A PatchGAN discriminator evaluates realism at the patch level during training, pushing the generator toward sharper local textures.

| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Inference time | ~400 ms | < 500 ms | ✅ Pass |
| Model size (generator) | 119 MB | < 200 MB | ✅ Pass |
| Parameters (generator) | 54 million | — | — |

**Training details:**

| Parameter | Value |
|-----------|-------|
| Dataset | VITON-HD (3,000 pairs) |
| Resolution | 512×384 |
| Batch size | 2 |
| Epochs | 35 |
| Optimizer | Adam (lr = 2e-4, betas 0.5/0.999) |
| Loss function | Adversarial Loss + L1 Loss |
| Training time | 4–5 hours on Kaggle T4 GPU |

---

## Installation & Setup

### Prerequisites

- Python 3.10+, Conda (Miniconda or Anaconda)
- 8 GB RAM minimum; 16 GB recommended
- NVIDIA GPU with CUDA recommended (CPU works but is slow)
- ~5 GB free disk space

### Step 1 — Clone the repository

```bash
git clone https://github.com/yourusername/virtual-tryon.git
cd virtual-tryon
```

### Step 2 — Create the Conda environment

```bash
# Recommended
conda env create -f environment.yml
conda activate tryon
```

Or manually:

```bash
conda create -n tryon python=3.10 -y
conda activate tryon

# CPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# GPU (CUDA 11.8)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
```

### Step 3 — Download model weights

Weights are not included in the repository due to file size. Download from the [GitHub Releases](https://github.com/yourusername/virtual-tryon/releases) page and extract, or place files manually:

```
weights/
  segmentation/unet.pth          # 119 MB
  warping/gmm_best.pth           # 390 MB
  synthesis/generator_best.pth   # 119 MB
```

Alternatively, train your own — see [Training Guide](#training-guide).

### Step 4 — Verify installation

```bash
conda run -n tryon python check_setup.py
```

Expected output confirms all dependencies, weights, test data, and GPU/CUDA are ready.

### Step 5 — Test the pipeline

```bash
conda run -n tryon python src/pipeline.py
```

### Step 6 — Launch the web interface

```bash
cd frontend
conda run -n tryon streamlit run app.py
```

Opens at `http://localhost:8501`. Upload a person image and garment image, click **Generate Try-On**, and get a result in 2–3 seconds.

### Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `conda activate tryon`, then `pip install -r requirements.txt` |
| Model weights not found | Check `weights/` directory; verify file sizes with `du -h weights/*/*.pth` |
| CUDA out of memory | Reduce batch size, close other GPU apps, or use CPU |
| Slow CPU inference | Expected (~15–20 s). Use a GPU for practical throughput |

---

## How It Works

### Python API

```python
from src.pipeline import TryOnPipeline, save_image

pipeline = TryOnPipeline(config={
    'seg_weights':   'weights/segmentation/unet.pth',
    'warp_weights':  'weights/warping/gmm_best.pth',
    'synth_weights': 'weights/synthesis/generator_best.pth',
})

result = pipeline.run(
    person_img_path="data/samples/persons/test_image1.jpg",
    garment_img_path="data/samples/garments/000010_1.jpg"
)

save_image(result, "my_tryon_result.jpg")
print(result.shape)  # (512, 384, 3)
```

### Running tests

```bash
# All tests
pytest tests/

# Specific module
pytest tests/test_segmentation.py -v

# With coverage report
pytest tests/ --cov=src --cov-report=html
```

---

## Training Guide

### Dataset structure

```
data/VITON-HD/
└── train/
    ├── image/             # Person images
    ├── cloth/             # Garment images
    ├── image-parse-v3/    # Segmentation masks
    ├── openpose_json/     # Pose keypoints
    └── openpose_img/      # Pose visualizations
```

Download from Kaggle: `marquis03/high-resolution-viton-zalando-dataset` (~15 GB, 11,647 training pairs).

### Training each module

All training scripts are in `notebooks/` and are designed to run on Kaggle with a T4 GPU.

| Module | Script | Key settings | Training time |
|--------|--------|--------------|---------------|
| Segmentation | `kaggle_train_segmentation_512x384.py` | Batch 8, 30 epochs, Adam 1e-4, CE+Dice loss | 2–3 hours |
| Warping | `kaggle_train_warping.py` | Batch 4, 40 epochs, Adam 1e-4, L1 loss | 3–4 hours |
| Synthesis | `kaggle_train_synthesis.py` | Batch 2, 35 epochs, Adam 2e-4, Adv+L1 loss | 4–5 hours |

**Training tips:**
- Always use a GPU — CPU training is impractically slow
- Save checkpoints every 5–10 epochs
- Monitor loss curves; reduce learning rate if loss plateaus
- Validate IoU/quality every epoch to catch overfitting early

---

## Results & Performance

### Overall pipeline

| Metric | Value |
|--------|-------|
| Total inference time | 2–3 seconds |
| Output resolution | 512×384 |
| Resolution vs baseline | 4× higher (256×192 → 512×384) |
| Total model size | ~628 MB (all four models) |
| GPU memory (inference) | ~2 GB |
| GPU memory (training) | ~14 GB |

### Resolution trade-off analysis

| Resolution | Quality | Inference | GPU memory | Decision |
|------------|---------|-----------|------------|----------|
| 256×192 | Baseline | ~1.5 s | ~1 GB | ❌ Too low quality |
| **512×384** | **4× better** | **~2.5 s** | **~2 GB** | **✅ Chosen** |
| 1024×768 | 16× better | OOM | > 16 GB | ❌ Not feasible |

### Hardware benchmarks

| Hardware | Inference time | Throughput |
|----------|----------------|------------|
| NVIDIA RTX 3080 (10 GB) | 1.8–2.2 s | 5–6 images / min |
| NVIDIA GTX 1660 Ti (6 GB) | 2.5–3.0 s | 3–4 images / min |
| CPU only (Intel i7) | 15–20 s | Not recommended |

### Sample test cases

| Pose | Garment | Result |
|------|---------|--------|
| Standing, neutral background | Blue casual t-shirt | Excellent fit, natural appearance |
| Side pose, complex background | White formal shirt | Good fit, minor edge artifacts |
| Dynamic pose, outdoor setting | Floral patterned dress | Pattern preserved, realistic draping |

### Test coverage

| Module | Tests | Coverage | Status |
|--------|-------|----------|--------|
| Pose estimation | 5 | 95% | ✅ All passing |
| Segmentation | 10 | 92% | ✅ All passing |
| Warping | 8 | 88% | ✅ All passing |
| Synthesis | 6 | 90% | ✅ All passing |
| Pipeline (end-to-end) | 3 | 85% | ✅ All passing |
| **Total** | **32** | **90%** | ✅ All passing |

### Comparison with existing systems

| System | Resolution | Inference | Quality | Custom models |
|--------|------------|-----------|---------|---------------|
| **Our system** | **512×384** | **2–3 s** | **High** | **Yes** |
| VITON (2018) | 256×192 | 1–2 s | Medium | Yes |
| CP-VTON | 256×192 | 2–3 s | Medium | Yes |
| ACGPN | 256×192 | 3–4 s | High | Yes |
| CatVTON | 1024×768 | 30–60 s (CPU) | Very High | No |

---

## Known Limitations

| Limitation | Impact | Planned mitigation |
|------------|--------|-------------------|
| Max 512×384 resolution | Fine details may be lost | Gradient checkpointing + FP16 for 1024×768 |
| Extreme body poses | Warping artifacts | Data augmentation with diverse poses |
| Busy/cluttered backgrounds | Segmentation accuracy drops | Background removal preprocessing |
| Upper body focus | Lower body garments less tested | Expand training data with pants/skirts |
| 2–3 s inference | Not suitable for live video | Model quantization + TensorRT |

---

## Future Scope

### Short-term (1–3 months)

- **Resolution upgrade** — gradient checkpointing + FP16 to reach 1024×768
- **Inference speedup** — quantization (INT8), knowledge distillation, TensorRT
- **Multi-garment support** — try on a full outfit (top + bottom) simultaneously
- **Mobile deployment** — ONNX/TFLite export for iOS and Android

### Medium-term (3–6 months)

- **Video try-on** — temporal consistency for live-feed applications
- **3D body reconstruction** — SMPL/SMPL-X integration for accurate fitting
- **Garment attribute control** — colour transfer, pattern editing, size adjustment
- **Body shape adaptation** — size-aware warping and fit simulation

### Long-term (6–12 months)

- **Diffusion model synthesis** — replace GAN with Stable Diffusion + ControlNet
- **Full e-commerce API** — RESTful pipeline with garment catalog integration
- **AR try-on** — real-time augmented reality via ARKit/ARCore
- **Multi-person try-on** — instance segmentation for group shopping

### Performance targets

| Metric | Current | Target | Timeline |
|--------|---------|--------|----------|
| Resolution | 512×384 | 1024×768 | 3 months |
| Inference time | 2–3 s | < 1 s | 3 months |
| IoU | 93.57% | > 95% | 2 months |
| Mobile support | No | Yes | 6 months |
| Video try-on | No | Yes | 6 months |
| AR integration | No | Yes | 12 months |

---

## Conclusion

This project delivers a complete, working virtual try-on system built from scratch. All four modules are trained, tested, and integrated into a single pipeline that produces a realistic result in 2–3 seconds.

The segmentation model exceeded its IoU target by over 13 percentage points. Pose detection runs at one-third the allowed latency. Output resolution is four times higher than baseline methods. All 32 unit tests pass at 90% coverage.

Architecturally, the system is modular by design — each module was built independently behind a standardised interface, meaning any individual component can be upgraded without touching the rest of the pipeline.

---

## References

1. Han, X. et al. (2018). *VITON: An Image-based Virtual Try-on Network.*
2. Wang, B. et al. (2018). *Toward Characteristic-Preserving Image-based Virtual Try-On Network (CP-VTON).*
3. Yang, H. et al. (2020). *Towards Photo-Realistic Virtual Try-On by Adaptively Generating-Preserving Image Content (ACGPN).*
4. Ronneberger, O. et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
5. Goodfellow, I. et al. (2014). *Generative Adversarial Networks.*
6. Isola, P. et al. (2017). *Image-to-Image Translation with Conditional Adversarial Networks (PatchGAN).*
7. Bookstein, F. (1989). *Principal Warps: Thin-Plate Splines and the Decomposition of Deformations.*
8. Lugaresi, C. et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines.*
9. Choi, S. et al. (2021). *VITON-HD: High-Resolution Virtual Try-On via Misalignment-Aware Normalization.*

**Frameworks:** [PyTorch](https://pytorch.org/) · [MediaPipe](https://mediapipe.dev/) · [Streamlit](https://streamlit.io/) · [OpenCV](https://opencv.org/)

---

*Made with ❤️ by the Virtual Try-On Team — NIT Jamshedpur, April 2026 · MIT License*
