import numpy as np
import torch
import cv2
from pathlib import Path
from skimage.metrics import structural_similarity as ssim_fn
import lpips
from pytorch_fid import fid_score

# ============================================================
# VIRTUAL TRY-ON — EVALUATION METRICS
# Owner: Ayush (Team Lead)
# Run this after pipeline produces results on VITON test set.
# ============================================================


# ── 1. SSIM ─────────────────────────────────────────────────
def compute_ssim(real: np.ndarray, generated: np.ndarray) -> float:
    """
    Structural Similarity Index — measures structural similarity.
    Range: 0 to 1. Target: > 0.75
    Inputs: two (H, W, 3) uint8 RGB images.
    """
    real_gray = cv2.cvtColor(real, cv2.COLOR_RGB2GRAY)
    gen_gray  = cv2.cvtColor(generated, cv2.COLOR_RGB2GRAY)
    score = ssim_fn(real_gray, gen_gray, data_range=255)
    return float(score)


# ── 2. LPIPS ────────────────────────────────────────────────
class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity.
    Lower is better. Measures perceptual quality.
    Initialise once, call compute() many times.
    """
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.model = lpips.LPIPS(net='vgg').to(device)
        self.model.eval()

    def compute(self, real: np.ndarray, generated: np.ndarray) -> float:
        """Inputs: two (H, W, 3) uint8 RGB images."""
        def to_tensor(img):
            t = torch.from_numpy(img).float() / 127.5 - 1.0  # [-1, 1]
            return t.permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.no_grad():
            score = self.model(to_tensor(real), to_tensor(generated))
        return float(score.item())


# ── 3. FID ──────────────────────────────────────────────────
def compute_fid(real_dir: str, generated_dir: str,
                device: str = 'cpu', batch_size: int = 8) -> float:
    """
    Fréchet Inception Distance — measures realism of generated images.
    Lower is better. Target: < 20.
    real_dir:      folder of ground-truth images
    generated_dir: folder of pipeline output images
    Both folders must contain .jpg or .png files, same count.
    """
    score = fid_score.calculate_fid_given_paths(
        [real_dir, generated_dir],
        batch_size=batch_size,
        device=device,
        dims=2048
    )
    return float(score)


# ── 4. Speed ────────────────────────────────────────────────
import time

def measure_inference_speed(pipeline, person_path: str,
                            garment_path: str, runs: int = 10) -> dict:
    """
    Measures average inference time per image.
    Target: < 2 seconds per image on GPU.
    """
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        pipeline.run(person_path, garment_path)
        times.append(time.perf_counter() - start)

    return {
        'avg_seconds': round(sum(times) / len(times), 3),
        'min_seconds': round(min(times), 3),
        'max_seconds': round(max(times), 3),
    }


# ── 5. Full Evaluation Runner ────────────────────────────────
def run_full_evaluation(real_dir: str, generated_dir: str,
                        device: str = 'cpu') -> dict:
    """
    Run all metrics on a folder of image pairs.
    real_dir and generated_dir must have matching filenames.

    Returns a summary dict with all scores.
    """
    real_paths = sorted(Path(real_dir).glob('*.jpg')) + \
                 sorted(Path(real_dir).glob('*.png'))
    gen_paths  = sorted(Path(generated_dir).glob('*.jpg')) + \
                 sorted(Path(generated_dir).glob('*.png'))

    assert len(real_paths) == len(gen_paths), \
        f"Mismatch: {len(real_paths)} real vs {len(gen_paths)} generated"

    lpips_metric = LPIPSMetric(device=device)
    ssim_scores, lpips_scores = [], []

    print(f"Evaluating {len(real_paths)} image pairs...")
    for real_path, gen_path in zip(real_paths, gen_paths):
        real = cv2.cvtColor(cv2.imread(str(real_path)), cv2.COLOR_BGR2RGB)
        gen  = cv2.cvtColor(cv2.imread(str(gen_path)),  cv2.COLOR_BGR2RGB)

        # Resize to standard if needed
        real = cv2.resize(real, (192, 256))
        gen  = cv2.resize(gen,  (192, 256))

        ssim_scores.append(compute_ssim(real, gen))
        lpips_scores.append(lpips_metric.compute(real, gen))

    fid = compute_fid(real_dir, generated_dir, device=device)

    results = {
        'num_images': len(real_paths),
        'SSIM':  {
            'mean': round(np.mean(ssim_scores), 4),
            'min':  round(np.min(ssim_scores),  4),
            'max':  round(np.max(ssim_scores),  4),
        },
        'LPIPS': {
            'mean': round(np.mean(lpips_scores), 4),
            'min':  round(np.min(lpips_scores),  4),
            'max':  round(np.max(lpips_scores),  4),
        },
        'FID': round(fid, 4),
    }

    _print_results(results)
    return results


def _print_results(results: dict):
    print("\n" + "="*45)
    print("       EVALUATION RESULTS SUMMARY")
    print("="*45)
    print(f"  Images evaluated : {results['num_images']}")
    print(f"  SSIM  (↑ >0.75)  : {results['SSIM']['mean']}  "
          f"[{results['SSIM']['min']} – {results['SSIM']['max']}]")
    print(f"  LPIPS (↓ lower)  : {results['LPIPS']['mean']}  "
          f"[{results['LPIPS']['min']} – {results['LPIPS']['max']}]")
    print(f"  FID   (↓ <20)    : {results['FID']}")
    print("="*45)

    # Pass/Fail indicators
    ssim_ok = results['SSIM']['mean'] >= 0.75
    fid_ok  = results['FID'] <= 20
    print(f"  SSIM target  : {'✅ PASS' if ssim_ok  else '❌ FAIL — needs improvement'}")
    print(f"  FID  target  : {'✅ PASS' if fid_ok   else '❌ FAIL — needs improvement'}")
    print("="*45 + "\n")


# ── Quick SSIM sanity check (run this anytime) ───────────────
if __name__ == "__main__":
    # Quick test with dummy images
    dummy_real = np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)
    dummy_gen  = np.random.randint(0, 255, (256, 192, 3), dtype=np.uint8)

    score = compute_ssim(dummy_real, dummy_gen)
    print(f"SSIM sanity check (random images, expect ~0): {score}")

    lpips_m = LPIPSMetric()
    score   = lpips_m.compute(dummy_real, dummy_gen)
    print(f"LPIPS sanity check: {score}")

    print("Evaluation module loaded successfully.")