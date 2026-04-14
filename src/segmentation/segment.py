import numpy as np
import cv2
import torch
import torch.nn as nn
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# SEGMENTATION MODULE
# Owner: Priyanshu
# Input:  person image (256, 192, 3) RGB uint8
# Output: body_mask (256,192) | cloth_mask (256,192) | full_seg (256,192)
# ============================================================


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """U-Net for 6-class human parsing (background/skin/hair/upper/lower/shoes)."""

    NUM_CLASSES = 6

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        # Encoder
        self.enc1 = DoubleConv(3, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        # Bottleneck
        self.bottleneck = DoubleConv(256, 512)
        # Decoder
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.out  = nn.Conv2d(64, self.NUM_CLASSES, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


class Segmenter:
    """
    Wraps UNet for inference. Follows interface_contract.py.

    Usage:
        seg = Segmenter(weights_path='weights/segmentation/unet.pth')
        result = seg.predict(person_image)
        # result['body_mask']  → (256,192) uint8 binary
        # result['cloth_mask'] → (256,192) uint8 binary
        # result['full_seg']   → (256,192) uint8 values 0-5
    """

    # Segmentation class indices
    CLASS_BACKGROUND  = 0
    CLASS_SKIN        = 1
    CLASS_HAIR        = 2
    CLASS_UPPER_CLOTH = 3
    CLASS_LOWER_CLOTH = 4
    CLASS_SHOES       = 5

    def __init__(self, weights_path: str = None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = UNet().to(self.device)
        self.model.eval()

        if weights_path:
            try:
                state = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state)
                print(f"[Segmenter] Loaded weights from {weights_path}")
            except Exception as e:
                print(f"[Segmenter] WARNING: Could not load weights: {e}")
        else:
            print("[Segmenter] No weights provided — running with random weights (stub mode).")

    def predict(self, image: np.ndarray) -> dict:
        """
        Args:
            image: (256, 192, 3) RGB uint8
        Returns:
            dict with body_mask, cloth_mask, full_seg
        """
        assert image.shape == (IMAGE_H, IMAGE_W, 3), \
            f"Expected ({IMAGE_H},{IMAGE_W},3), got {image.shape}"

        # Preprocess: normalize to [-1, 1]
        x = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)
        x = x / 127.5 - 1.0
        x = x.to(self.device)

        with torch.no_grad():
            logits = self.model(x)           # (1, 6, H, W)
            pred   = logits.argmax(dim=1)    # (1, H, W)
            full_seg = pred.squeeze(0).cpu().numpy().astype(np.uint8)  # (H, W)

        # Post-process: morphological cleanup
        full_seg = self._clean_mask(full_seg)

        body_mask  = self._make_binary(full_seg, [
            self.CLASS_SKIN, self.CLASS_UPPER_CLOTH,
            self.CLASS_LOWER_CLOTH, self.CLASS_HAIR
        ])
        cloth_mask = self._make_binary(full_seg, [
            self.CLASS_UPPER_CLOTH
        ])

        return {
            'body_mask':  body_mask,
            'cloth_mask': cloth_mask,
            'full_seg':   full_seg,
        }

    def _make_binary(self, seg: np.ndarray, class_ids: list) -> np.ndarray:
        """Create binary mask for given class IDs."""
        mask = np.zeros_like(seg, dtype=np.uint8)
        for cid in class_ids:
            mask[seg == cid] = 1
        return mask

    def _clean_mask(self, seg: np.ndarray) -> np.ndarray:
        """Morphological cleanup to remove noise and fill holes."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        return cleaned
