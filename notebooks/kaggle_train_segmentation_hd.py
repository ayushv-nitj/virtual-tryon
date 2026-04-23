"""
KAGGLE NOTEBOOK: Train Segmentation at Full 1024×768 Resolution
================================================================

This notebook trains the U-Net segmentation model at full VITON-HD resolution
for maximum quality results.

SETUP INSTRUCTIONS:
1. Create new Kaggle notebook
2. Add VITON-HD dataset: marquis03/high-resolution-viton-zalando-dataset
3. Enable GPU (T4 x2 recommended)
4. Copy this code and run

Expected training time: 2-3 hours
Expected model size: ~500MB (larger due to higher resolution)
Expected performance: Better IoU due to higher resolution
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================

# Full VITON-HD resolution
IMG_HEIGHT = 768
IMG_WIDTH = 1024
NUM_CLASSES = 6

# Training parameters
BATCH_SIZE = 4  # Reduced due to higher resolution
LEARNING_RATE = 1e-4
EPOCHS = 30
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

print(f"Training at resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
print(f"Device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")

# ============================================================
# U-NET MODEL (Updated for higher resolution)
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=6):
        super().__init__()
        
        # Encoder (downsampling)
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(512, 1024)
        
        # Decoder (upsampling)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        # Final classifier
        self.final = nn.Conv2d(64, num_classes, 1)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        return self.final(d1)

# ============================================================
# DATASET CLASS
# ============================================================

class VitonHDDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Paths
        self.img_dir = self.data_dir / split / 'image'
        self.parse_dir = self.data_dir / split / 'image-parse-v3'
        
        # Get all image files
        self.image_files = sorted([f.name for f in self.img_dir.glob('*.jpg')])
        
        print(f"{split.upper()} dataset: {len(self.image_files)} images")
        
        # VITON-HD parse map colors (RGB)
        self.parse_colors = {
            0: [0, 0, 0],        # background
            1: [128, 0, 128],    # hair
            2: [255, 0, 0],      # face
            3: [0, 255, 0],      # upper_clothes
            4: [0, 0, 255],      # pants
            5: [255, 255, 0],    # left_shoe
            6: [255, 0, 255],    # right_shoe
            7: [0, 255, 255],    # left_leg
            8: [128, 128, 0],    # right_leg
            9: [128, 0, 0],      # left_arm
            10: [0, 128, 0],     # right_arm
            11: [0, 0, 128],     # bag
            12: [128, 128, 128], # scarf
            13: [64, 0, 0],      # skirt
            14: [192, 0, 0],     # face_neck
            15: [64, 128, 0],    # left_hand
            16: [192, 128, 0],   # right_hand
            17: [64, 0, 128],    # feet
            18: [192, 0, 128],   # dress
            19: [64, 128, 128],  # something_else
        }
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        
        # Load image
        img_path = self.img_dir / img_name
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
        
        # Load parse map
        parse_name = img_name.replace('.jpg', '.png')
        parse_path = self.parse_dir / parse_name
        
        if parse_path.exists():
            parse_map = cv2.imread(str(parse_path))
            parse_map = cv2.cvtColor(parse_map, cv2.COLOR_BGR2RGB)
            parse_map = cv2.resize(parse_map, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
            
            # Convert RGB parse map to class indices
            mask = self.rgb_to_class_mask(parse_map)
        else:
            # Fallback: create dummy mask
            mask = np.zeros((IMG_HEIGHT, IMG_WIDTH), dtype=np.uint8)
        
        # Convert to tensors
        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy(mask).long()
        
        return image, mask
    
    def rgb_to_class_mask(self, rgb_mask):
        """Convert RGB parse map to class indices (simplified mapping)."""
        h, w = rgb_mask.shape[:2]
        class_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Simplified mapping to 6 classes
        for y in range(h):
            for x in range(w):
                pixel = rgb_mask[y, x]
                
                # Map to our 6 classes
                if np.array_equal(pixel, [0, 0, 0]):  # background
                    class_mask[y, x] = 0
                elif np.array_equal(pixel, [255, 0, 0]) or np.array_equal(pixel, [192, 0, 0]):  # face/skin
                    class_mask[y, x] = 1
                elif np.array_equal(pixel, [128, 0, 128]):  # hair
                    class_mask[y, x] = 2
                elif np.array_equal(pixel, [0, 255, 0]) or np.array_equal(pixel, [192, 0, 128]):  # upper clothes/dress
                    class_mask[y, x] = 3
                elif np.array_equal(pixel, [0, 0, 255]) or np.array_equal(pixel, [64, 0, 0]):  # pants/skirt
                    class_mask[y, x] = 4
                elif np.array_equal(pixel, [255, 255, 0]) or np.array_equal(pixel, [255, 0, 255]):  # shoes
                    class_mask[y, x] = 5
                else:
                    # Default to background for unknown colors
                    class_mask[y, x] = 0
        
        return class_mask

# ============================================================
# LOSS FUNCTIONS
# ============================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_one_hot = torch.zeros_like(pred)
        target_one_hot.scatter_(1, target.unsqueeze(1), 1)
        
        intersection = (pred * target_one_hot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2 * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

def compute_iou(pred, target, num_classes=6):
    """Compute IoU for each class."""
    pred = torch.argmax(pred, dim=1)
    ious = []
    
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        
        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        
        if union == 0:
            iou = 1.0  # Perfect IoU for classes not present
        else:
            iou = intersection / union
        
        ious.append(iou.item())
    
    return ious

# ============================================================
# TRAINING LOOP
# ============================================================

def train_model():
    # Dataset paths (adjust for Kaggle)
    data_dir = '/kaggle/input/datasets/marquis03/high-resolution-viton-zalando-dataset'
    
    # Create datasets
    train_dataset = VitonHDDataset(data_dir, 'train')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=2,
        pin_memory=True
    )
    
    # Model, loss, optimizer
    model = UNet(in_channels=3, num_classes=NUM_CLASSES).to(DEVICE)
    
    # Combined loss
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training loop
    best_iou = 0.0
    train_losses = []
    train_ious = []
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        epoch_ious = []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}')
        
        for batch_idx, (images, masks) in enumerate(pbar):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            # Forward pass
            outputs = model(images)
            
            # Compute losses
            ce = ce_loss(outputs, masks)
            dice = dice_loss(outputs, masks)
            loss = ce + dice
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
            # Compute IoU
            with torch.no_grad():
                batch_ious = compute_iou(outputs, masks)
                epoch_ious.append(batch_ious)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'IoU': f'{np.mean(batch_ious):.4f}'
            })
        
        # Epoch statistics
        avg_loss = epoch_loss / len(train_loader)
        avg_ious = np.mean(epoch_ious, axis=0)
        mean_iou = np.mean(avg_ious)
        
        train_losses.append(avg_loss)
        train_ious.append(mean_iou)
        
        print(f'Epoch {epoch+1}/{EPOCHS}:')
        print(f'  Loss: {avg_loss:.4f}')
        print(f'  Mean IoU: {mean_iou:.4f}')
        print(f'  Class IoUs: {[f"{iou:.3f}" for iou in avg_ious]}')
        
        # Learning rate scheduling
        scheduler.step(avg_loss)
        
        # Save best model
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(model.state_dict(), 'unet_hd_best.pth')
            print(f'  ✅ New best IoU: {best_iou:.4f} - Model saved!')
        
        print('-' * 60)
    
    # Final save
    torch.save(model.state_dict(), 'unet_hd_final.pth')
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_ious)
    plt.title('Training IoU')
    plt.xlabel('Epoch')
    plt.ylabel('Mean IoU')
    
    plt.tight_layout()
    plt.savefig('training_curves_hd.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n🎉 Training completed!")
    print(f"📊 Best IoU: {best_iou:.4f}")
    print(f"💾 Models saved: unet_hd_best.pth, unet_hd_final.pth")
    
    return model

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    print("="*60)
    print("🎯 TRAINING SEGMENTATION AT FULL HD RESOLUTION")
    print("="*60)
    print(f"Resolution: {IMG_WIDTH}×{IMG_HEIGHT}")
    print(f"Expected training time: 2-3 hours")
    print(f"Expected model size: ~500MB")
    print("="*60)
    
    # Train the model
    model = train_model()
    
    print("\n✅ Training complete! Download the model files:")
    print("   - unet_hd_best.pth (best IoU)")
    print("   - unet_hd_final.pth (final epoch)")
    print("   - training_curves_hd.png (training plots)")