# config.py
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).parent
DATA_DIR    = ROOT_DIR / 'data'
WEIGHTS_DIR = ROOT_DIR / 'weights'
RESULTS_DIR = ROOT_DIR / 'results'
SAMPLES_DIR = DATA_DIR / 'samples'

# ── Image Settings ─────────────────────────────────────────────────────
IMG_HEIGHT = 256
IMG_WIDTH  = 192
IMG_SIZE   = (IMG_HEIGHT, IMG_WIDTH)   # (H, W)

# ── Model Weights Paths ─────────────────────────────────────────────────
POSE_WEIGHTS  = WEIGHTS_DIR / 'pose'  / 'pose_model.pth'
SEG_WEIGHTS   = WEIGHTS_DIR / 'segmentation' / 'seg_model.pth'
WARP_WEIGHTS  = WEIGHTS_DIR / 'warping'      / 'warp_model.pth'
SYNTH_WEIGHTS = WEIGHTS_DIR / 'synthesis'    / 'synth_model.pth'

# ── Training Settings ───────────────────────────────────────────────────
BATCH_SIZE    = 8
LEARNING_RATE = 0.0001
NUM_EPOCHS    = 100
DEVICE        = 'cuda'   # change to 'cpu' if no GPU
