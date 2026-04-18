"""
Segmentation Training Script — Priyanshu
=========================================
Trains UNet on a (image, mask) dataset.

Run from project root:
    conda activate tryon
    python src/segmentation/train.py --data data/VITON/train --epochs 50 --save weights/segmentation/unet.pth

Dataset directory must have:
    <data>/
      images/   ← RGB .jpg person images
      masks/    ← .png masks, pixel values 0-5

Label mapping (adapt from ModaNet as needed):
    0 = background
    1 = skin
    2 = hair
    3 = upper_cloth
    4 = lower_cloth
    5 = shoes
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.segmentation.segment import UNet, SegmentationDataset, compute_iou, NUM_CLASSES


def train(data_dir: str, epochs: int, batch_size: int,
          lr: float, save_path: str, val_split: float = 0.1):

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    # ── Dataset ──────────────────────────────────────────────
    full_ds = SegmentationDataset(data_dir, augment=True)
    val_len  = max(1, int(len(full_ds) * val_split))
    train_len = len(full_ds) - val_len
    train_ds, val_ds = random_split(full_ds, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {train_len} | Val: {val_len}")

    # ── Model ─────────────────────────────────────────────────
    model     = UNet(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()          # handles multi-class per-pixel
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    best_iou = 0.0
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)                    # (B, 6, H, W)
            loss   = criterion(logits, masks)       # CrossEntropy expects (B,C,H,W),(B,H,W)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ── Validate ──────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        val_iou  = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                val_loss += criterion(logits, masks).item()
                preds    = logits.argmax(dim=1)
                val_iou += compute_iou(preds, masks)

        val_loss /= len(val_loader)
        val_iou  /= len(val_loader)
        scheduler.step()

        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train_loss: {train_loss:.4f} | "
              f"val_loss: {val_loss:.4f} | "
              f"val_IoU: {val_iou:.4f}")

        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), save_path)
            print(f"  ✅ Saved best model (IoU={best_iou:.4f}) → {save_path}")

    print(f"\nTraining complete. Best IoU: {best_iou:.4f}")
    print(f"Target IoU > 0.80 — {'PASSED ✅' if best_iou > 0.80 else 'not yet — keep training'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',       default='data/VITON/train',
                        help='Dataset root (must have images/ and masks/ subdirs)')
    parser.add_argument('--epochs',     type=int,   default=50)
    parser.add_argument('--batch_size', type=int,   default=4)
    parser.add_argument('--lr',         type=float, default=1e-3)
    parser.add_argument('--save',       default='weights/segmentation/unet.pth')
    args = parser.parse_args()

    train(args.data, args.epochs, args.batch_size, args.lr, args.save)
