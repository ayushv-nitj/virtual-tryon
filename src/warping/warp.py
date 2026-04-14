import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# GARMENT WARPING MODULE
# Owner: Aditya
# Input:  garment (256,192,3) + keypoints (17,3) + body_mask (256,192)
# Output: warped_cloth (256,192,3) | warp_mask (256,192)
# ============================================================

NUM_CONTROL_POINTS = 25


class FeatureExtractor(nn.Module):
    """Lightweight CNN to extract spatial features from an image."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),   nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class TPSEstimator(nn.Module):
    """Predicts TPS control point offsets from correlated features."""

    def __init__(self, feature_h: int, feature_w: int):
        super().__init__()
        flat_dim = 256 * feature_h * feature_w
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, 512), nn.ReLU(inplace=True),
            nn.Linear(512, NUM_CONTROL_POINTS * 2),  # (x,y) per control point
            nn.Tanh(),  # clamp to [-1, 1]
        )

    def forward(self, x):
        return self.fc(x).view(-1, NUM_CONTROL_POINTS, 2)


class GMM(nn.Module):
    """
    Geometric Matching Module (CP-VTON style).
    Learns to warp a garment onto a body using TPS.
    Input channels: cloth=3, body_representation=4 (mask + 3-ch pose)
    """

    FEATURE_H = IMAGE_H // 8   # 32
    FEATURE_W = IMAGE_W // 8   # 24

    def __init__(self):
        super().__init__()
        self.cloth_extractor = FeatureExtractor(in_ch=3)
        self.body_extractor  = FeatureExtractor(in_ch=4)   # body_mask(1) + pose_map(3)
        self.tps = TPSEstimator(self.FEATURE_H, self.FEATURE_W)

    def forward(self, cloth: torch.Tensor, body_repr: torch.Tensor):
        """
        cloth:      (B, 3, H, W)
        body_repr:  (B, 4, H, W)  — concat of body_mask + pose_map
        Returns:    warped cloth (B, 3, H, W)
        """
        cf = self.cloth_extractor(cloth)
        bf = self.body_extractor(body_repr)
        # Simple correlation: element-wise product then TPS estimation
        corr = cf * bf
        theta = self.tps(corr)   # (B, N, 2) control point offsets

        # Build sampling grid from control points via TPS
        grid = self._tps_grid(theta, cloth.shape)
        warped = F.grid_sample(cloth, grid, align_corners=True, padding_mode='border')
        return warped

    def _tps_grid(self, theta: torch.Tensor, shape: tuple) -> torch.Tensor:
        """
        Approximate TPS grid from control point offsets.
        Uses bilinear interpolation over a regular grid perturbed by offsets.
        """
        B, _, H, W = shape
        device = theta.device

        # Regular grid in [-1, 1]
        base_grid = self._make_base_grid(B, H, W, device)  # (B, H, W, 2)

        # Spread control point offsets across the grid (simplified)
        # For a full TPS, you'd solve the TPS kernel — this is a learnable approximation
        offset = theta.mean(dim=1, keepdim=True).unsqueeze(1)  # (B,1,1,2)
        offset = offset.expand(B, H, W, 2) * 0.1  # small perturbation scale

        grid = (base_grid + offset).clamp(-1, 1)
        return grid

    def _make_base_grid(self, B, H, W, device):
        xs = torch.linspace(-1, 1, W, device=device)
        ys = torch.linspace(-1, 1, H, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        base = torch.stack([grid_x, grid_y], dim=-1)  # (H, W, 2)
        return base.unsqueeze(0).expand(B, -1, -1, -1)


class GarmentWarper:
    """
    Wraps GMM for inference. Follows interface_contract.py.

    Usage:
        warper = GarmentWarper(weights_path='weights/warping/gmm.pth')
        result = warper.predict(garment, body_mask, keypoints)
        # result['warped_cloth'] → (256,192,3) uint8
        # result['warp_mask']    → (256,192) uint8 binary
    """

    def __init__(self, weights_path: str = None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = GMM().to(self.device)
        self.model.eval()

        if weights_path:
            try:
                state = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state)
                print(f"[GarmentWarper] Loaded weights from {weights_path}")
            except Exception as e:
                print(f"[GarmentWarper] WARNING: Could not load weights: {e}")
        else:
            print("[GarmentWarper] No weights — running stub mode.")

    def predict(self, garment: np.ndarray,
                body_mask: np.ndarray,
                keypoints: np.ndarray) -> dict:
        """
        Args:
            garment:   (256, 192, 3) RGB uint8
            body_mask: (256, 192) uint8 binary
            keypoints: (17, 3) float32
        Returns:
            dict with warped_cloth and warp_mask
        """
        assert garment.shape   == (IMAGE_H, IMAGE_W, 3)
        assert body_mask.shape == (IMAGE_H, IMAGE_W)
        assert keypoints.shape == (17, 3)

        # Build pose_map from keypoints (simple dot rendering)
        pose_map = self._keypoints_to_map(keypoints)

        # Preprocess tensors
        cloth_t = self._to_tensor(garment)                          # (1,3,H,W)
        mask_t  = torch.from_numpy(body_mask).float().unsqueeze(0).unsqueeze(0).to(self.device)
        pose_t  = self._to_tensor(pose_map)                         # (1,3,H,W)
        body_repr = torch.cat([mask_t, pose_t], dim=1)              # (1,4,H,W)

        with torch.no_grad():
            warped_t = self.model(cloth_t, body_repr)               # (1,3,H,W)

        warped_cloth = self._to_image(warped_t)                     # (H,W,3) uint8
        warp_mask    = self._compute_warp_mask(warped_cloth)        # (H,W) uint8

        return {
            'warped_cloth': warped_cloth,
            'warp_mask':    warp_mask,
        }

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """(H,W,3) uint8 → (1,3,H,W) float32 in [-1,1]."""
        t = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        return (t / 127.5 - 1.0).to(self.device)

    def _to_image(self, t: torch.Tensor) -> np.ndarray:
        """(1,3,H,W) float32 [-1,1] → (H,W,3) uint8."""
        t = t.squeeze(0).permute(1, 2, 0)
        t = ((t + 1.0) * 127.5).clamp(0, 255).byte()
        return t.cpu().numpy()

    def _keypoints_to_map(self, keypoints: np.ndarray) -> np.ndarray:
        """Render keypoints as a heatmap image (H,W,3) uint8."""
        pose_map = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        for kpt in keypoints:
            x, y, conf = int(kpt[0]), int(kpt[1]), kpt[2]
            if conf > 0.5 and 0 <= x < IMAGE_W and 0 <= y < IMAGE_H:
                cv2.circle(pose_map, (x, y), 4, (255, 255, 255), -1)
        return pose_map

    def _compute_warp_mask(self, warped_cloth: np.ndarray) -> np.ndarray:
        """Binary mask: 1 where warped cloth has content (non-black pixels)."""
        gray = cv2.cvtColor(warped_cloth, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 10, 1, cv2.THRESH_BINARY)
        # Dilate to fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.dilate(mask, kernel, iterations=1)
        return mask.astype(np.uint8)
