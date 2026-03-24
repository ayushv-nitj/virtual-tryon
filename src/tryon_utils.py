import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# VIRTUAL TRY-ON — SHARED UTILITIES
# Owner: Ayush (Team Lead)
# Run from project root: python -m src.tryon_utils
# Import in modules: from src.tryon_utils import load_image
# ============================================================

IMAGE_H = 256
IMAGE_W = 192

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ── Image I/O ────────────────────────────────────────────────
def load_image(path: str) -> np.ndarray:
    """Load image as (H, W, 3) RGB uint8, resized to standard."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.resize(img, (IMAGE_W, IMAGE_H))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(image: np.ndarray, path: str):
    """Save (H, W, 3) RGB uint8 image to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, out)


# ── Tensor Conversion ────────────────────────────────────────
def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 → (1, 3, H, W) float32 in [-1, 1]."""
    t = torch.from_numpy(image).float() / 127.5 - 1.0
    return t.permute(2, 0, 1).unsqueeze(0)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """(1, 3, H, W) float32 [-1,1] → (H, W, 3) uint8."""
    t = tensor.squeeze(0).permute(1, 2, 0)
    t = ((t + 1.0) * 127.5).clamp(0, 255).byte()
    return t.cpu().numpy()


def mask_to_tensor(mask: np.ndarray) -> torch.Tensor:
    """(H, W) uint8 binary → (1, 1, H, W) float32."""
    return torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)


# ── Visualization ────────────────────────────────────────────
def show_pipeline_result(person: np.ndarray, garment: np.ndarray,
                         result: np.ndarray, save_path: str = None):
    """Display person | garment | result side by side."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, img, title in zip(
        axes,
        [person, garment, result],
        ['Person', 'Garment', 'Try-On Result']
    ):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    plt.show()


def overlay_mask(image: np.ndarray, mask: np.ndarray,
                 color=(0, 255, 0), alpha=0.4) -> np.ndarray:
    """Overlay a binary mask on an image for debugging."""
    overlay = image.copy()
    overlay[mask == 1] = (
        (1 - alpha) * image[mask == 1] +
        alpha * np.array(color)
    ).astype(np.uint8)
    return overlay


def get_device() -> str:
    return DEVICE


def print_config():
    print("\n--- Utility Defaults ---")
    print(f"  IMAGE_H : {IMAGE_H}")
    print(f"  IMAGE_W : {IMAGE_W}")
    print(f"  DEVICE  : {DEVICE}")
    print("------------------------\n")


if __name__ == "__main__":
    print_config()
    print("tryon_utils.py loaded successfully.")