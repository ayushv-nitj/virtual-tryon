import numpy as np
import torch
import torch.nn as nn
from src.interface_contract import IMAGE_H, IMAGE_W

# ============================================================
# IMAGE SYNTHESIS MODULE
# Owner: Muskan
# Input:  person(3) + warped_cloth(3) + pose_map(3) + body_mask(1) = 10ch
# Output: try_on_image (256,192,3) uint8
# ============================================================


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNetGenerator(nn.Module):
    """
    U-Net Generator (Pix2Pix style).
    in_ch = 10: person(3) + warped_cloth(3) + pose_map(3) + body_mask(1)
    out_ch = 3: RGB try-on image
    """

    def __init__(self, in_ch: int = 10, out_ch: int = 3):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        # Encoder
        self.enc1 = DoubleConv(in_ch, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        # Decoder
        self.up4  = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3  = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2  = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1  = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.out  = nn.Sequential(
            nn.Conv2d(64, out_ch, 1),
            nn.Tanh()  # output in [-1, 1]
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)


class PatchGANDiscriminator(nn.Module):
    """
    70×70 PatchGAN Discriminator.
    Classifies each patch of the image as real or fake.
    in_ch = 6: person(3) + try_on(3)
    """

    def __init__(self, in_ch: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, padding=1),  # patch output
        )

    def forward(self, x):
        return self.net(x)


class Synthesizer:
    """
    Wraps UNetGenerator for inference. Follows interface_contract.py.

    Usage:
        synth = Synthesizer(weights_path='weights/synthesis/generator.pth')
        result = synth.predict(person, warped_cloth, pose_map, body_mask)
        # result['try_on_image'] → (256,192,3) uint8
    """

    def __init__(self, weights_path: str = None):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.generator = UNetGenerator(in_ch=10, out_ch=3).to(self.device)
        self.generator.eval()

        if weights_path:
            try:
                state = torch.load(weights_path, map_location=self.device)
                self.generator.load_state_dict(state)
                print(f"[Synthesizer] Loaded weights from {weights_path}")
            except Exception as e:
                print(f"[Synthesizer] WARNING: Could not load weights: {e}")
        else:
            print("[Synthesizer] No weights — running stub mode.")

    def predict(self, person: np.ndarray,
                warped_cloth: np.ndarray,
                pose_map: np.ndarray,
                body_mask: np.ndarray) -> dict:
        """
        Args:
            person:       (256, 192, 3) RGB uint8
            warped_cloth: (256, 192, 3) RGB uint8
            pose_map:     (256, 192, 3) RGB uint8
            body_mask:    (256, 192) uint8 binary
        Returns:
            dict with try_on_image (256, 192, 3) uint8
        """
        assert person.shape       == (IMAGE_H, IMAGE_W, 3)
        assert warped_cloth.shape == (IMAGE_H, IMAGE_W, 3)
        assert pose_map.shape     == (IMAGE_H, IMAGE_W, 3)
        assert body_mask.shape    == (IMAGE_H, IMAGE_W)

        # Build 10-channel input tensor
        p  = self._img_to_tensor(person)        # (1,3,H,W)
        wc = self._img_to_tensor(warped_cloth)  # (1,3,H,W)
        pm = self._img_to_tensor(pose_map)      # (1,3,H,W)
        bm = torch.from_numpy(body_mask).float().unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,H,W)

        x = torch.cat([p, wc, pm, bm], dim=1)  # (1,10,H,W)

        with torch.no_grad():
            out = self.generator(x)             # (1,3,H,W) in [-1,1]

        try_on = self._tensor_to_img(out)       # (H,W,3) uint8

        return {'try_on_image': try_on}

    def _img_to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """(H,W,3) uint8 → (1,3,H,W) float32 in [-1,1]."""
        t = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
        return (t / 127.5 - 1.0).to(self.device)

    def _tensor_to_img(self, t: torch.Tensor) -> np.ndarray:
        """(1,3,H,W) float32 [-1,1] → (H,W,3) uint8."""
        t = t.squeeze(0).permute(1, 2, 0)
        t = ((t + 1.0) * 127.5).clamp(0, 255).byte()
        return t.cpu().numpy()
