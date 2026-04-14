import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# SEGMENTATION MODULE
# Owner: Priyanshu
# Input:  person image (256, 192, 3) RGB uint8
# Output: body_mask (256,192) | cloth_mask (256,192) | full_seg (256,192)
# Classes: 0=background 1=skin 2=hair 3=upper_cloth 4=lower_cloth 5=shoes
# ============================================================

NUM_CLASSES = 6


# ── Model ────────────────────────────────────────────────────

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
    """
    U-Net for 6-class human parsing.
    Input:  (B, 3, 256, 192)
    Output: (B, 6, 256, 192) — raw logits per class
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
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
        self.out  = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b),  e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


# ── Metrics ──────────────────────────────────────────────────

def compute_iou(pred: torch.Tensor, target: torch.Tensor,
                num_classes: int = NUM_CLASSES) -> float:
    """
    Mean IoU over all classes.
    pred:   (B, H, W) long — predicted class per pixel
    target: (B, H, W) long — ground truth class per pixel
    """
    iou_per_class = []
    for cls in range(num_classes):
        pred_c   = (pred == cls)
        target_c = (target == cls)
        intersection = (pred_c & target_c).sum().float()
        union        = (pred_c | target_c).sum().float()
        if union == 0:
            continue  # class not present — skip
        iou_per_class.append((intersection / union).item())
    return sum(iou_per_class) / len(iou_per_class) if iou_per_class else 0.0


# ── Dataset ──────────────────────────────────────────────────

class SegmentationDataset(torch.utils.data.Dataset):
    """
    Minimal dataset loader for (image, mask) pairs.

    Expects directory structure:
        root/
          images/  ← RGB .jpg files
          masks/   ← single-channel .png files, pixel values 0-5

    Priyanshu: adapt this to ModaNet or VITON label format as needed.
    """

    def __init__(self, root: str, augment: bool = False):
        import os
        self.img_dir  = os.path.join(root, 'images')
        self.mask_dir = os.path.join(root, 'masks')
        self.files    = sorted(os.listdir(self.img_dir))
        self.augment  = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        import os
        name = self.files[idx]
        img  = cv2.imread(os.path.join(self.img_dir, name))
        img  = cv2.resize(img, (IMAGE_W, IMAGE_H))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask_name = name.replace('.jpg', '.png')
        mask = cv2.imread(os.path.join(self.mask_dir, mask_name),
                          cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMAGE_W, IMAGE_H),
                          interpolation=cv2.INTER_NEAREST)
        mask = np.clip(mask, 0, NUM_CLASSES - 1)

        # Normalize image to [-1, 1]
        img_t  = torch.from_numpy(img).float().permute(2, 0, 1) / 127.5 - 1.0
        mask_t = torch.from_numpy(mask).long()
        return img_t, mask_t


# ── Inference wrapper ────────────────────────────────────────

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

    CLASS_BACKGROUND  = 0
    CLASS_SKIN        = 1
    CLASS_HAIR        = 2
    CLASS_UPPER_CLOTH = 3
    CLASS_LOWER_CLOTH = 4
    CLASS_SHOES       = 5

    # Colour map for visualisation (BGR)
    COLOUR_MAP = {
        0: (0,   0,   0),    # background — black
        1: (255, 200, 150),  # skin       — peach
        2: (80,  50,  30),   # hair       — brown
        3: (0,   120, 255),  # upper cloth— blue
        4: (0,   200, 100),  # lower cloth— green
        5: (60,  60,  60),   # shoes      — dark grey
    }

    def __init__(self, weights_path: str = None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model  = UNet().to(self.device)
        self.model.eval()

        if weights_path:
            try:
                state = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state)
                print(f"[Segmenter] Loaded weights from {weights_path}")
            except Exception as e:
                print(f"[Segmenter] WARNING: Could not load weights: {e}")
        else:
            print("[Segmenter] No weights — running in stub mode (random weights).")

    def predict(self, image: np.ndarray) -> dict:
        """
        Args:
            image: (256, 192, 3) RGB uint8
        Returns:
            dict with body_mask, cloth_mask, full_seg
        """
        assert image.shape == (IMAGE_H, IMAGE_W, 3), \
            f"Expected ({IMAGE_H},{IMAGE_W},3), got {image.shape}"

        x = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)
        x = (x / 127.5 - 1.0).to(self.device)

        with torch.no_grad():
            logits   = self.model(x)                                    # (1,6,H,W)
            pred     = logits.argmax(dim=1)                             # (1,H,W)
            full_seg = pred.squeeze(0).cpu().numpy().astype(np.uint8)   # (H,W)

        full_seg   = self._clean_mask(full_seg)
        body_mask  = self._make_binary(full_seg, [
            self.CLASS_SKIN, self.CLASS_UPPER_CLOTH,
            self.CLASS_LOWER_CLOTH, self.CLASS_HAIR
        ])
        cloth_mask = self._make_binary(full_seg, [self.CLASS_UPPER_CLOTH])

        return {
            'body_mask':  body_mask,
            'cloth_mask': cloth_mask,
            'full_seg':   full_seg,
        }

    def visualise(self, full_seg: np.ndarray) -> np.ndarray:
        """Render a colour-coded segmentation map for debugging. Returns BGR uint8."""
        vis = np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)
        for cls_id, colour in self.COLOUR_MAP.items():
            vis[full_seg == cls_id] = colour
        return vis

    # ── helpers ──────────────────────────────────────────────

    def _make_binary(self, seg: np.ndarray, class_ids: list) -> np.ndarray:
        mask = np.zeros_like(seg, dtype=np.uint8)
        for cid in class_ids:
            mask[seg == cid] = 1
        return mask

    def _clean_mask(self, seg: np.ndarray) -> np.ndarray:
        """Morphological close+open to remove noise and fill holes."""
        kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(seg, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN,  kernel)
        return cleaned
