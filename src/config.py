# ============================================================
# VIRTUAL TRY-ON — CENTRAL CONFIG
# Owner: Ayush (Team Lead)
# Everyone imports from here. Never hardcode paths or values.
# ============================================================
import torch

CONFIG = {
    # ── Image Standard ───────────────────────────────────────
    'image_height': 256,
    'image_width':  192,

    # ── Device ───────────────────────────────────────────────
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',

    # ── Dataset Paths ────────────────────────────────────────
    'viton_train_dir': 'data/VITON/train',
    'viton_test_dir':  'data/VITON/test',
    'samples_dir':     'data/samples',

    # ── Model Weight Paths ───────────────────────────────────
    'pose_weights':  'weights/pose/',
    'seg_weights':   'weights/seg/unet.pth',
    'warp_weights':  'weights/warp/gmm.pth',
    'synth_weights': 'weights/synth/generator.pth',

    # ── Training Hyperparameters ─────────────────────────────
    'batch_size':    4,
    'num_epochs':    100,
    'learning_rate': 0.0002,
    'beta1':         0.5,   # Adam optimizer
    'beta2':         0.999,

    # ── Loss Weights (for Muskan — Synthesis) ────────────────
    'lambda_l1':         10.0,
    'lambda_perceptual':  5.0,
    'lambda_gan':         1.0,

    # ── Evaluation Targets ───────────────────────────────────
    'target_ssim': 0.75,
    'target_fid':  20.0,

    # ── Inference ────────────────────────────────────────────
    'target_inference_seconds': 2.0,
}